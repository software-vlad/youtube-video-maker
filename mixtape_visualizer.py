"""
mixtape_visualizer.py
=====================
Modern OpenCV + NumPy + Pillow library for rendering 30-60+ minute
AI music mixtape visualizers.

Layered Architecture (back -> front):
  1. Cross-dissolving panoramic background images (wide open vista + subtle Ken Burns)
  2. Bright, clear ~20% translucent atmospheric veil (airy & legible, never dark/muddy)
  3. High-craft cozy analog studio room (panoramic loft sill, satin plank walnut
     floor with masked palette bounce, soft woven heirloom Persian rug, 3D-shaded
     studio monitors with bass-reactive Kevlar woofers, boutique tweed tube guitar
     amp with antique brass corners, 3D-perspective walnut turntable + brushed-silver
     Hi-Fi receiver with machined metallic knobs, backlit dual VU meters & glass
     vacuum tubes, fenestrated Monstera & lush Ficus/Palm indoor botanicals, warm
     translucent linen floor lamp, soft optical Edison lights, rising musical notes
     & ambient golden dust motes)
  4. Spatial visionOS-style frosted-glass Music Showcase (LARGE 340px album artwork
     with soft Gaussian ambient glow, BIG 76px bold Song Title with smart multi-line
     wrap, BIG 44px Artist Name, silky rounded gradient scrubber & uniform tabular
     timers — NO lyrics) topped flush by big, luminous, color-adaptive capsule EQ
     bars that blend seamlessly into any sky or backdrop!

100% stateless `render_frame(t)` (random seek / storyboard / parallel safe).
"""

from __future__ import annotations

import math
import os
import subprocess
import wave
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class TrackSpec:
    song_name: str
    artist_name: str
    background_image: Union[str, np.ndarray]
    album_artwork: Optional[Union[str, np.ndarray]] = None
    lyrics: Optional[Union[str, List[Tuple[float, str]]]] = None  # Accepted & ignored (no lyrics displayed)
    duration: Optional[float] = None
    start_time: Optional[float] = None
    audio_path: Optional[str] = None


@dataclass
class VisualizerConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    crossfade_duration: float = 3.0
    veil_opacity: float = 0.20          # ~20% clear airy translucent veil
    ken_burns_amount: float = 0.030
    num_eq_bars: int = 64
    studio_room_enabled: bool = True
    show_mixtape_progress: bool = True
    show_track_counter: bool = True
    show_vinyl_peek: bool = False       # Clean modern hero artwork by default
    note_emission_rate: float = 1.0
    mote_count: int = 44
    font_bold_path: Optional[str] = None
    font_regular_path: Optional[str] = None
    font_mono_path: Optional[str] = None
    seed: int = 2026


# ---------------------------------------------------------------------------
# Core Math & Fast Compositing Helpers
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _format_mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _find_font(preferred: Optional[str], kind: str = "regular") -> Optional[str]:
    if preferred and os.path.exists(preferred):
        return preferred
    if kind == "bold":
        candidates = [
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
    elif kind == "mono":
        candidates = [
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
            "C:/Windows/Fonts/consolab.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/opentype/tlwg/Loma.otf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _draw_text_top_aligned(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int, int],
    anchor_offset_ref: Optional[str] = None,
) -> int:
    bb = font.getbbox(anchor_offset_ref or text)
    y_adj = pos[1] - bb[1]
    draw.text((pos[0], y_adj), text, font=font, fill=fill)
    return max(1, bb[3] - bb[1])


def _load_image_bgr(src: Union[str, np.ndarray]) -> np.ndarray:
    if isinstance(src, np.ndarray):
        img = src.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {src}")
    return img


def _cover_resize(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(target_w / w, target_h / h)
    nw, nh = int(math.ceil(w * scale)), int(math.ceil(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()


class CachedSprite:
    """Pre-multiplied BGRA sprite with uint16 fixed-point blending + opaque-row memcpy."""

    def __init__(self, bgra: np.ndarray, x: int = 0, y: int = 0):
        a_chan = bgra[:, :, 3]
        ys, xs = np.where(a_chan > 0)
        if len(xs) == 0:
            self.empty = True
            self.x, self.y, self.w, self.h = x, y, 0, 0
            return
        self.empty = False
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = bgra[y0:y1, x0:x1].copy()
        self.x = x + x0
        self.y = y + y0
        self.h, self.w = crop.shape[:2]
        self.bgr_u8 = crop[:, :, :3].copy()
        self.all_opaque = bool(np.all(crop[:, :, 3] == 255))

        row_min_a = crop[:, :, 3].min(axis=1)
        opaque_rows = np.where(row_min_a == 255)[0]
        self.opaque_y0 = int(opaque_rows[0]) if (len(opaque_rows) > 0 and np.all(row_min_a[opaque_rows[0]:] == 255)) else self.h

        a_u16 = crop[:, :, 3:4].astype(np.uint16)
        self.fg_u16 = crop[:, :, :3].astype(np.uint16) * a_u16
        self.inv_a_u16 = 255 - a_u16

    def blend_onto(self, dst_bgr: np.ndarray, x: Optional[int] = None, y: Optional[int] = None) -> None:
        if self.empty:
            return
        px = self.x if x is None else x
        py = self.y if y is None else y
        dh, dw = dst_bgr.shape[:2]
        x0, y0 = max(0, px), max(0, py)
        x1, y1 = min(dw, px + self.w), min(dh, py + self.h)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0 = x0 - px, y0 - py
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

        if self.all_opaque:
            dst_bgr[y0:y1, x0:x1] = self.bgr_u8[sy0:sy1, sx0:sx1]
            return

        if sy1 > self.opaque_y0 and sy0 < self.opaque_y0:
            split_s = self.opaque_y0
            split_d = y0 + (split_s - sy0)
            roi_top = dst_bgr[y0:split_d, x0:x1].astype(np.uint16)
            out_top = (self.fg_u16[sy0:split_s, sx0:sx1] + roi_top * self.inv_a_u16[sy0:split_s, sx0:sx1] + 127) // 255
            dst_bgr[y0:split_d, x0:x1] = out_top.astype(np.uint8)
            dst_bgr[split_d:y1, x0:x1] = self.bgr_u8[split_s:sy1, sx0:sx1]
            return

        if sy0 >= self.opaque_y0:
            dst_bgr[y0:y1, x0:x1] = self.bgr_u8[sy0:sy1, sx0:sx1]
            return

        roi = dst_bgr[y0:y1, x0:x1].astype(np.uint16)
        out = (self.fg_u16[sy0:sy1, sx0:sx1] + roi * self.inv_a_u16[sy0:sy1, sx0:sx1] + 127) // 255
        dst_bgr[y0:y1, x0:x1] = out.astype(np.uint8)


def _alpha_composite_roi(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    patch = src_bgra[sy0:sy1, sx0:sx1]
    if opacity >= 0.999:
        a = patch[:, :, 3:4].astype(np.uint16)
    else:
        a = (patch[:, :, 3:4].astype(np.float32) * opacity).astype(np.uint16)
    roi = dst_bgr[y0:y1, x0:x1].astype(np.uint16)
    fg = patch[:, :, :3].astype(np.uint16)
    out = (fg * a + roi * (255 - a) + 127) // 255
    dst_bgr[y0:y1, x0:x1] = out.astype(np.uint8)


def _additive_blend_roi(dst_bgr: np.ndarray, glow_bgr: np.ndarray, x: int, y: int, scale: float) -> None:
    if scale <= 0.01:
        return
    gh, gw = glow_bgr.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + gw), min(dh, y + gh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    patch = glow_bgr[sy0:sy1, sx0:sx1]
    if abs(scale - 1.0) > 0.02:
        patch = cv2.convertScaleAbs(patch, alpha=scale)
    dst_bgr[y0:y1, x0:x1] = cv2.add(dst_bgr[y0:y1, x0:x1], patch)


# ---------------------------------------------------------------------------
# Color Palette Extraction (Rich, Luminous, Harmonious)
# ---------------------------------------------------------------------------

def extract_image_palette(bg_bgr: np.ndarray, art_bgr: Optional[np.ndarray] = None, n_colors: int = 7) -> Dict[str, np.ndarray]:
    small_bg = cv2.resize(bg_bgr, (80, 45), interpolation=cv2.INTER_AREA)
    samples = [small_bg.reshape(-1, 3)]
    if art_bgr is not None:
        small_art = cv2.resize(art_bgr, (48, 48), interpolation=cv2.INTER_AREA)
        samples.append(small_art.reshape(-1, 3))
        samples.append(small_art.reshape(-1, 3))

    pixels = np.vstack(samples).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, n_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=n_colors).astype(np.float32)
    counts /= max(1.0, counts.sum())

    scored = []
    for i, c_bgr in enumerate(centers):
        c_u8 = np.uint8([[np.clip(c_bgr, 0, 255)]])
        h, s, v = cv2.cvtColor(c_u8, cv2.COLOR_BGR2HSV)[0, 0]
        sat_n = s / 255.0
        val_n = v / 255.0
        score = (sat_n ** 1.3) * 2.4 + (1.0 - abs(val_n - 0.68)) * 0.45 + counts[i] * 0.35
        scored.append((score, c_bgr.astype(np.float32), float(h), sat_n))

    scored.sort(key=lambda x: x[0], reverse=True)

    def _boost(bgr: np.ndarray, min_s: float = 190.0, min_v: float = 195.0, max_v: float = 242.0) -> np.ndarray:
        c_u8 = np.uint8([[np.clip(bgr, 0, 255)]])
        hsv = cv2.cvtColor(c_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[0, 0, 1] = max(hsv[0, 0, 1], min_s)
        hsv[0, 0, 2] = np.clip(hsv[0, 0, 2], min_v, max_v)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    primary = _boost(scored[0][1], min_s=195.0, min_v=198.0)
    p_h = scored[0][2]

    secondary_raw = scored[1][1] if len(scored) > 1 else primary
    best_sec = -1.0
    for _, col, h, sat_n in scored[1:]:
        dh = min(abs(h - p_h), 180.0 - abs(h - p_h))
        sc = (dh / 90.0) * 0.72 + (sat_n ** 1.2) * 1.15
        if sc > best_sec:
            best_sec = sc
            secondary_raw = col
    secondary = _boost(secondary_raw, min_s=185.0, min_v=192.0)

    if np.linalg.norm(primary - secondary) < 55.0:
        hsv = cv2.cvtColor(np.uint8([[primary]]), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[0, 0, 0] = (hsv[0, 0, 0] + 28.0) % 180.0
        hsv[0, 0, 2] = min(244.0, hsv[0, 0, 2] + 18.0)
        secondary = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    highlight = np.clip(primary * 0.56 + np.array([245.0, 250.0, 255.0], dtype=np.float32) * 0.44, 0, 255)
    ambient = small_bg.mean(axis=(0, 1)).astype(np.float32)

    return {
        "primary": primary,
        "secondary": secondary,
        "highlight": highlight,
        "ambient": ambient,
    }


def blend_palettes(p1: Dict[str, np.ndarray], p2: Dict[str, np.ndarray], t: float) -> Dict[str, np.ndarray]:
    return {k: (p1[k] * (1.0 - t) + p2[k] * t).astype(np.float32) for k in p1}


# ---------------------------------------------------------------------------
# Audio Analyzer
# ---------------------------------------------------------------------------

def _read_audio_mono(path: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        with wave.open(path, "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return arr, sr

    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32), target_sr


def get_audio_duration(path: str) -> float:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        with wave.open(path, "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path]
    return float(subprocess.check_output(cmd, text=True).strip())


class AudioFeatureTimeline:
    def __init__(self, fps: int, eq: np.ndarray, peaks: np.ndarray, bass: np.ndarray, mid: np.ndarray, high: np.ndarray, onset: np.ndarray):
        self.fps = fps
        self.eq = eq
        self.peaks = peaks
        self.bass = bass
        self.mid = mid
        self.high = high
        self.onset = onset
        self.n_frames = len(bass)

    @staticmethod
    def _compute_peaks(eq: np.ndarray, fps: int) -> np.ndarray:
        decay = 0.92 ** (30.0 / max(1.0, float(fps)))
        peaks = np.empty_like(eq)
        peaks[0] = eq[0]
        for i in range(1, len(eq)):
            peaks[i] = np.maximum(eq[i], peaks[i - 1] * decay)
        return peaks

    @classmethod
    def from_audio_samples(cls, samples: np.ndarray, sr: int, fps: int, num_bars: int, total_duration: float) -> "AudioFeatureTimeline":
        n_frames = max(1, int(math.ceil(total_duration * fps)))
        n_fft = 4096
        hop = max(1, int(round(sr / fps)))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        window = np.hanning(n_fft).astype(np.float32)

        f_min, f_max = 36.0, min(15500.0, sr * 0.48)
        edges = np.geomspace(f_min, f_max, num_bars + 2)
        fb = np.zeros((num_bars, len(freqs)), dtype=np.float32)
        for b in range(num_bars):
            left, center, right = edges[b], edges[b + 1], edges[b + 2]
            up = (freqs >= left) & (freqs <= center)
            down = (freqs > center) & (freqs <= right)
            if center > left:
                fb[b, up] = (freqs[up] - left) / (center - left)
            if right > center:
                fb[b, down] = (right - freqs[down]) / (right - center)
            tilt = (center / 140.0) ** 0.38
            fb[b] *= tilt / max(1e-6, fb[b].sum())

        pad_len = n_fft // 2
        padded = np.pad(samples, (pad_len, n_fft + hop * n_frames), mode="constant")

        eq_raw = np.zeros((n_frames, num_bars), dtype=np.float32)
        bass_raw = np.zeros(n_frames, dtype=np.float32)
        mid_raw = np.zeros(n_frames, dtype=np.float32)
        high_raw = np.zeros(n_frames, dtype=np.float32)

        bass_mask = (freqs >= 24.0) & (freqs <= 135.0)
        mid_mask = (freqs > 220.0) & (freqs <= 2400.0)
        high_mask = (freqs > 3800.0) & (freqs <= 14500.0)

        chunk = 512
        for start in range(0, n_frames, chunk):
            end = min(n_frames, start + chunk)
            idxs = np.arange(start, end) * hop
            frames = np.stack([padded[i : i + n_fft] for i in idxs], axis=0) * window[None, :]
            mag = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
            eq_raw[start:end] = mag @ fb.T
            bass_raw[start:end] = mag[:, bass_mask].mean(axis=1)
            mid_raw[start:end] = mag[:, mid_mask].mean(axis=1)
            high_raw[start:end] = mag[:, high_mask].mean(axis=1)

        def _norm(arr: np.ndarray, pct: float = 98.5) -> np.ndarray:
            logged = np.log1p(arr * 3.4)
            ceil = np.percentile(logged, pct) + 1e-6
            return np.clip(logged / ceil, 0.0, 1.0)

        eq_norm = _norm(eq_raw, 98.5)
        bass_n = _norm(bass_raw, 98.0)
        mid_n = _norm(mid_raw, 98.0)
        high_n = _norm(high_raw, 98.0)

        eq_smooth = np.zeros_like(eq_norm)
        b_sm = np.zeros_like(bass_n)
        m_sm = np.zeros_like(mid_n)
        h_sm = np.zeros_like(high_n)
        onset = np.zeros_like(bass_n)

        atk, rel = 0.65, 0.25
        for i in range(n_frames):
            if i == 0:
                eq_smooth[i] = eq_norm[i]
                b_sm[i], m_sm[i], h_sm[i] = bass_n[i], mid_n[i], high_n[i]
            else:
                prev = eq_smooth[i - 1]
                cur = eq_norm[i]
                alpha = np.where(cur > prev, atk, rel)
                eq_smooth[i] = prev + alpha * (cur - prev)
                b_sm[i] = b_sm[i - 1] + (0.68 if bass_n[i] > b_sm[i - 1] else 0.24) * (bass_n[i] - b_sm[i - 1])
                m_sm[i] = m_sm[i - 1] + (0.55 if mid_n[i] > m_sm[i - 1] else 0.20) * (mid_n[i] - m_sm[i - 1])
                h_sm[i] = h_sm[i - 1] + (0.60 if high_n[i] > h_sm[i - 1] else 0.22) * (high_n[i] - h_sm[i - 1])
                flux = max(0.0, (bass_n[i] - bass_n[i - 1]) * 1.4 + (mid_n[i] - mid_n[i - 1]) * 0.8)
                onset[i] = min(1.0, max(onset[i - 1] * 0.72, flux * 2.4))

        kernel = np.array([0.14, 0.72, 0.14], dtype=np.float32)
        eq_polished = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, eq_smooth).astype(np.float32)
        peaks = cls._compute_peaks(eq_polished, fps)
        return cls(fps, eq_polished, peaks, b_sm, m_sm, h_sm, onset)

    @classmethod
    def synthetic(cls, duration: float, fps: int, num_bars: int, seed: int = 42) -> "AudioFeatureTimeline":
        n_frames = max(1, int(math.ceil(duration * fps)))
        t = np.arange(n_frames, dtype=np.float32) / float(fps)
        rng = np.random.default_rng(seed)

        beat_hz = 92.0 / 60.0
        kick = np.exp(-((t * beat_hz) % 1.0) * 4.8)
        snare = np.exp(-(((t * beat_hz + 0.5) % 1.0)) * 5.5) * 0.85
        groove = 0.72 + 0.18 * np.sin(2 * math.pi * t / 14.0) + 0.10 * np.sin(2 * math.pi * t / 3.5)

        x = np.linspace(0.0, 1.0, num_bars, dtype=np.float32)[None, :]
        bass_bump = np.exp(-((x - 0.14) / 0.16) ** 2) * (0.32 + 0.66 * kick[:, None])
        mid_body = np.exp(-((x - 0.48) / 0.25) ** 2) * (0.44 + 0.44 * snare[:, None] + 0.14 * np.sin(2 * math.pi * t[:, None] * 0.8))
        high_spark = np.exp(-((x - 0.81) / 0.18) ** 2) * (0.28 + 0.36 * (0.5 + 0.5 * np.sin(2 * math.pi * t[:, None] * beat_hz * 2.0)))

        crest_pos = 0.18 + 0.60 * (0.5 + 0.5 * np.sin(2 * math.pi * t[:, None] * 0.24))
        melody = np.exp(-((x - crest_pos) / 0.11) ** 2) * 0.44

        jitter = rng.uniform(0.86, 1.14, (n_frames, num_bars)).astype(np.float32)
        eq = np.clip((bass_bump + mid_body + high_spark + melody) * groove[:, None] * jitter, 0.10, 0.98)

        for i in range(1, n_frames):
            eq[i] = eq[i - 1] * 0.32 + eq[i] * 0.68

        eq_f32 = eq.astype(np.float32)
        peaks = cls._compute_peaks(eq_f32, fps)
        bass = np.clip(eq[:, : max(2, num_bars // 6)].mean(axis=1) * 1.18, 0, 1)
        mid = np.clip(eq[:, num_bars // 6 : num_bars // 2].mean(axis=1) * 1.18, 0, 1)
        high = np.clip(eq[:, num_bars // 2 :].mean(axis=1) * 1.25, 0, 1)
        onset = np.clip(kick * 0.85, 0, 1).astype(np.float32)
        return cls(fps, eq_f32, peaks, bass, mid, high, onset)

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
        idx = int(np.clip(round(t * self.fps), 0, self.n_frames - 1))
        return self.eq[idx], self.peaks[idx], float(self.bass[idx]), float(self.mid[idx]), float(self.high[idx]), float(self.onset[idx])


# ---------------------------------------------------------------------------
# Procedural Material & Volumetric Shaders (Zero Cartoon Outlines!)
# ---------------------------------------------------------------------------

def _tex_walnut_wood(w: int, h: int, base_rgb: Tuple[int, int, int] = (86, 54, 34), horizontal: bool = True, seed: int = 11) -> np.ndarray:
    w, h = max(4, int(w)), max(4, int(h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / max(1.0, w), yy / max(1.0, h)
    along, across = (u, v) if horizontal else (v, u)

    rng = np.random.default_rng(seed)
    warp = 0.08 * np.sin(along * 7.5 + 0.5) + 0.04 * np.cos(along * 19.0)
    rings = np.sin((across * 17.0 + warp * 8.0) * math.pi)
    fine_grain = np.sin((across * 90.0 + along * 11.0) * math.pi) * 0.35
    pores = rng.normal(0, 2.8, (h, w))

    tone = rings * 10.5 + fine_grain * 4.5 + pores
    bevel = 1.0 - 0.18 * ((across - 0.5) * 2.0) ** 2 + 0.06 * (1.0 - across)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    for c in range(3):
        ch = (base_rgb[c] + tone * (0.9 if c == 0 else (0.72 if c == 1 else 0.52))) * bevel
        out[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    out[:, :, 3] = 255
    return out


def _tex_brushed_metal(w: int, h: int, base_rgb: Tuple[int, int, int] = (206, 202, 194), seed: int = 23) -> np.ndarray:
    w, h = max(4, int(w)), max(4, int(h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / max(1.0, w), yy / max(1.0, h)
    rng = np.random.default_rng(seed)
    streak = rng.normal(0, 4.0, (h, 1)).repeat(w, axis=1) + rng.normal(0, 1.2, (h, w))
    sheen = 22.0 * np.exp(-((u * 0.65 + v * 0.35 - 0.38) / 0.22) ** 2) - 14.0 * v
    out = np.zeros((h, w, 4), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.clip(base_rgb[c] + streak + sheen, 0, 255).astype(np.uint8)
    out[:, :, 3] = 255
    return out


def _tex_tweed_grille(w: int, h: int) -> np.ndarray:
    w, h = max(8, int(w)), max(8, int(h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / max(1.0, w), yy / max(1.0, h)
    diag1 = np.sin((xx + yy) * 0.85) * 10.5
    diag2 = np.cos((xx - yy) * 0.85) * 8.5
    weave = np.sin(xx * 1.45) * 5.5 + np.sin(yy * 1.45) * 5.5
    dist = np.sqrt(((u - 0.5) * 1.0) ** 2 + ((v - 0.52) * (h / max(1.0, w))) ** 2)
    cone_sh = -30.0 * np.exp(-((dist - 0.22) / 0.16) ** 2) - 26.0 * (dist < 0.14)
    vig = -28.0 * ((u - 0.5) * 2.0) ** 4 - 28.0 * ((v - 0.5) * 2.0) ** 4

    base = np.array([176.0, 148.0, 112.0], dtype=np.float32)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    delta = diag1 * 0.6 + diag2 * 0.4 + weave + cone_sh + vig
    for c in range(3):
        out[:, :, c] = np.clip(base[c] + delta * (1.0 if c < 2 else 0.82), 0, 255).astype(np.uint8)
    out[:, :, 3] = 255
    return out


def _paste_rounded_texture(canvas: Image.Image, x0: int, y0: int, tex_rgba: np.ndarray, radius: int, rim_highlight: bool = True) -> None:
    h, w = tex_rgba.shape[:2]
    if w <= 2 or h <= 2:
        return
    arr = tex_rgba.copy()
    if rim_highlight:
        arr[0:2, :, :3] = np.clip(arr[0:2, :, :3].astype(np.int16) + 22, 0, 255).astype(np.uint8)
        arr[-2:, :, :3] = np.clip(arr[-2:, :, :3].astype(np.int16) - 24, 0, 255).astype(np.uint8)
    pil_tex = Image.fromarray(arr, mode="RGBA")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    pil_tex.putalpha(mask)
    canvas.alpha_composite(pil_tex, (x0, y0))


def _draw_soft_shadow(canvas: Image.Image, cx: float, cy: float, rx: float, ry: float, strength: float = 0.65) -> None:
    pad = int(math.ceil(max(rx, ry) * 0.60)) + 6
    bw = int(math.ceil(rx * 2)) + 2 * pad
    bh = int(math.ceil(ry * 2)) + 2 * pad
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    dx = (xx - bw * 0.5) / max(1.0, rx)
    dy = (yy - bh * 0.5) / max(1.0, ry)
    r2 = dx * dx + dy * dy
    alpha = np.exp(-r2 * 1.45) * (r2 < 2.4) * (255.0 * strength)
    sh_rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
    sh_rgba[:, :, 0] = 14
    sh_rgba[:, :, 1] = 9
    sh_rgba[:, :, 2] = 6
    sh_rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(sh_rgba, mode="RGBA"), (int(round(cx - bw * 0.5)), int(round(cy - bh * 0.5))))


def _draw_3d_metallic_knob(canvas: Image.Image, cx: float, cy: float, r: float, angle_deg: float = -40.0, dark: bool = False) -> None:
    """Machined conical specular 3D rotary knob with cast shadow (zero cartoon outline!)."""
    d = max(8, int(math.ceil(r * 2.8)))
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    mid = (d - 1) * 0.5
    dx = (xx - mid) / max(1.0, r)
    dy = (yy - mid) / max(1.0, r)
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    out = np.zeros((d, d, 4), dtype=np.float32)
    s_dx = (xx - (mid + r * 0.16)) / max(1.0, r * 1.05)
    s_dy = (yy - (mid + r * 0.22)) / max(1.0, r * 1.05)
    sh_a = np.exp(-(s_dx * s_dx + s_dy * s_dy) * 1.8) * 130.0
    out[:, :, 3] = sh_a

    conic = np.cos(2.0 * (ang + 0.75)) * 28.0 + 18.0 * np.clip(-dx - dy, -1, 1)
    if dark:
        base = 52.0 + conic * 0.65
        rim = 148.0 + conic * 0.9
    else:
        base = 178.0 + conic
        rim = 112.0 + conic * 0.8

    in_face = dist <= 0.78
    in_bevel = (dist > 0.78) & (dist <= 1.0)
    for c in range(3):
        out[in_bevel, c] = np.clip(rim[in_bevel], 0, 255)
        out[in_face, c] = np.clip(base[in_face], 0, 255)
    out[dist <= 1.0, 3] = np.clip((1.03 - dist[dist <= 1.0]) / 0.08, 0, 1) * 255.0

    pil = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
    dr = ImageDraw.Draw(pil)
    rad_a = math.radians(angle_deg - 90.0)
    ix0, iy0 = mid + r * 0.22 * math.cos(rad_a), mid + r * 0.22 * math.sin(rad_a)
    ix1, iy1 = mid + r * 0.72 * math.cos(rad_a), mid + r * 0.72 * math.sin(rad_a)
    ind_col = (242, 236, 224, 245) if dark else (44, 42, 42, 235)
    dr.line([(ix0, iy0), (ix1, iy1)], fill=ind_col, width=max(1, int(round(r * 0.18))))
    canvas.alpha_composite(pil, (int(round(cx - mid)), int(round(cy - mid))))


# ---------------------------------------------------------------------------
# High-Craft Cozy Analog Studio Room Layer (Modern Architectural Loft)
# ---------------------------------------------------------------------------

class StudioRoomLayer:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.sx = width / 1920.0
        self.sy = height / 1080.0
        self.sc = min(self.sx, self.sy)

        full_room_bgra = self._build_static_studio_bgra()
        self.static_strips = self._build_tight_strips(full_room_bgra)

        # Build floor-bounce mask STRICTLY within center rug/floor zone (NEVER over amps)
        self.floor_y0 = int(round(858 * self.sy))
        fh = self.h - self.floor_y0
        yy_f, xx_f = np.mgrid[0:fh, 0:self.w].astype(np.float32)
        uf = (xx_f / self.w - 0.5) * 2.0
        vf = yy_f / max(1.0, fh)
        lat_mask = np.clip((0.64 - np.abs(uf)) / 0.16, 0.0, 1.0)
        self.floor_bounce_mask = (np.exp(-(uf * uf * 2.5)) * (1.0 - vf) ** 1.3 * lat_mask * 0.22)[:, :, None].astype(np.float32)

        self.left_foliage = CachedSprite(self._build_left_foliage_bgra(), 0, int(round(460 * self.sy)))
        self.right_foliage = CachedSprite(self._build_right_foliage_bgra(), int(round(1660 * self.sx)), int(round(460 * self.sy)))

        self.bulb_positions = self._get_bulb_positions()
        self.ceiling_glow_bgr, _ = self._build_ceiling_glow_strip()
        self.lamp_glow_bgr, self.lamp_glow_pos = self._build_lamp_glow_patch()
        self.tube_glow_bgr, self.tube_glow_pos = self._build_tube_glow_patch()

        # Studio monitors at x=326 & x=1594 -> clean clearance outside Music Showcase [436..1484]!
        self.woofer_sprite = self._build_3d_woofer_sprite(int(round(88 * self.sx)))
        self.left_woofer_center = (int(round(326 * self.sx)), int(round(714 * self.sy)))
        self.right_woofer_center = (int(round(1594 * self.sx)), int(round(714 * self.sy)))

        self.vu_left_pivot = (int(round(1666 * self.sx)), int(round(842 * self.sy)))
        self.vu_right_pivot = (int(round(1712 * self.sx)), int(round(842 * self.sy)))
        self.vu_radius = int(round(16 * self.sc))

        self.tt_platter_center = (int(round(1708 * self.sx)), int(round(758 * self.sy)))
        self.tt_platter_rx = int(round(52 * self.sx))

        self.note_emitters = [
            (int(round(326 * self.sx)), int(round(588 * self.sy)), -0.14),
            (int(round(206 * self.sx)), int(round(738 * self.sy)), -0.22),
            (int(round(1594 * self.sx)), int(round(588 * self.sy)), 0.14),
            (int(round(1716 * self.sx)), int(round(726 * self.sy)), 0.22),
        ]

    def _build_tight_strips(self, full_bgra: np.ndarray) -> List[CachedSprite]:
        top_h = int(round(80 * self.sy))
        bot_y = int(round(842 * self.sy))
        left_w = int(round(402 * self.sx))
        right_x = int(round(1518 * self.sx))

        candidates = [
            CachedSprite(full_bgra[0:top_h, 0:self.w], 0, 0),
            CachedSprite(full_bgra[bot_y:self.h, 0:self.w], 0, bot_y),
            CachedSprite(full_bgra[top_h:bot_y, 0:left_w], 0, top_h),
            CachedSprite(full_bgra[top_h:bot_y, right_x:self.w], right_x, top_h),
        ]
        return [s for s in candidates if not s.empty]

    def _get_bulb_positions(self) -> List[Tuple[int, int, float]]:
        xs = [190, 480, 795, 1125, 1440, 1730]
        ys = [28.0 + 22.0 * (1.0 - ((x - 960.0) / 960.0) ** 2) for x in xs]
        return [(int(round(x * self.sx)), int(round(y * self.sy)), 0.85 + 0.15 * (i % 2)) for i, (x, y) in enumerate(zip(xs, ys))]

    def _build_radial_glow_bgr(self, diameter: int, bgr: Tuple[int, int, int]) -> np.ndarray:
        d = max(16, int(round(diameter * self.sc)))
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        cx = (d - 1) * 0.5
        r = np.sqrt((xx - cx) ** 2 + (yy - cx) ** 2) / (d * 0.5)
        falloff = np.clip(1.0 - r, 0.0, 1.0) ** 2.6
        out = np.zeros((d, d, 3), dtype=np.float32)
        out[:, :, 0] = bgr[0] * falloff
        out[:, :, 1] = bgr[1] * falloff
        out[:, :, 2] = bgr[2] * falloff
        return np.clip(out, 0, 255).astype(np.uint8)

    def _build_ceiling_glow_strip(self) -> Tuple[np.ndarray, int]:
        gh = int(round(170 * self.sy))
        strip = np.zeros((gh, self.w, 3), dtype=np.uint8)
        bulb_bgr = self._build_radial_glow_bgr(200, (54, 96, 126))
        bh, bw = bulb_bgr.shape[:2]
        for bx, by, _ in self.bulb_positions:
            _additive_blend_roi(strip, bulb_bgr, bx - bw // 2, by + int(round(2 * self.sy)) - bh // 2, 1.0)
        return strip, gh

    def _build_lamp_glow_patch(self) -> Tuple[np.ndarray, Tuple[int, int]]:
        lamp_bgr = self._build_radial_glow_bgr(460, (54, 96, 128))
        cx, cy = int(round(1824 * self.sx)), int(round(478 * self.sy))
        return lamp_bgr, (cx - lamp_bgr.shape[1] // 2, cy - lamp_bgr.shape[0] // 2)

    def _build_tube_glow_patch(self) -> Tuple[np.ndarray, Tuple[int, int]]:
        tube_bgr = self._build_radial_glow_bgr(140, (38, 72, 128))
        cx, cy = int(round(206 * self.sx)), int(round(875 * self.sy))
        return tube_bgr, (cx - tube_bgr.shape[1] // 2, cy - tube_bgr.shape[0] // 2)

    def _build_heirloom_persian_rug_rgba(self, w: int = 1440, h: int = 720) -> np.ndarray:
        madder = (128, 38, 42)
        deep_madder = (92, 26, 30)
        indigo = (32, 42, 68)
        ochre = (194, 152, 86)
        sand = (224, 210, 182)
        sage = (62, 96, 88)

        img = Image.new("RGBA", (w, h), madder + (255,))
        draw = ImageDraw.Draw(img)

        for inset, col in [
            (0, indigo), (14, ochre), (22, sand), (32, indigo),
            (94, sand), (104, ochre), (116, sage), (128, madder),
        ]:
            draw.rectangle([inset, inset, w - 1 - inset, h - 1 - inset], fill=col + (255,))

        c_off = 63
        for cx_b in (c_off, w - 1 - c_off):
            for cy_b in (c_off, h - 1 - c_off):
                draw.ellipse([cx_b - 22, cy_b - 22, cx_b + 22, cy_b + 22], fill=ochre + (255,))
                draw.ellipse([cx_b - 13, cy_b - 13, cx_b + 13, cy_b + 13], fill=madder + (255,))
                draw.ellipse([cx_b - 5, cy_b - 5, cx_b + 5, cy_b + 5], fill=sand + (255,))

        n_horiz = 26
        for i in range(1, n_horiz):
            x = int(c_off + (w - 1 - 2 * c_off) * (i / n_horiz))
            for y in (c_off, h - 1 - c_off):
                draw.ellipse([x - 14, y - 14, x + 14, y + 14], fill=ochre + (255,))
                draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=madder + (255,))
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=sand + (255,))
                draw.ellipse([x - 21, y - 4, x - 14, y + 4], fill=sage + (255,))
                draw.ellipse([x + 14, y - 4, x + 21, y + 4], fill=sage + (255,))

        n_vert = 12
        for i in range(1, n_vert):
            y = int(c_off + (h - 1 - 2 * c_off) * (i / n_vert))
            for x in (c_off, w - 1 - c_off):
                draw.ellipse([x - 14, y - 14, x + 14, y + 14], fill=ochre + (255,))
                draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=madder + (255,))
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=sand + (255,))

        ix0, iy0, ix1, iy1 = 128, 128, w - 129, h - 129
        sp_w, sp_h = 175, 124
        for cx_c, cy_c, sx_c, sy_c in [(ix0, iy0, 1, 1), (ix1, iy0, -1, 1), (ix0, iy1, 1, -1), (ix1, iy1, -1, -1)]:
            pts = [(cx_c, cy_c)]
            for k in range(25):
                u = k / 24.0
                ang = u * math.pi * 0.5
                pts.append((cx_c + sx_c * sp_w * math.cos(ang), cy_c + sy_c * sp_h * math.sin(ang)))
            draw.polygon(pts, fill=indigo + (255,))

        for gx in range(ix0 + 52, ix1 - 42, 74):
            for gy in range(iy0 + 44, iy1 - 36, 60):
                draw.ellipse([gx - 12, gy - 10, gx + 12, gy + 10], outline=deep_madder + (255,), width=2)
                draw.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=sage + (255,))
                draw.ellipse([gx - 2, gy - 2, gx + 2, gy + 2], fill=ochre + (255,))

        cx, cy = w // 2, h // 2
        for r, col in [(192, sand), (180, indigo), (154, ochre), (136, sage), (104, madder), (72, indigo), (44, ochre), (19, sand)]:
            pts = []
            n_pts = 360
            for k in range(n_pts):
                ang = 2.0 * math.pi * k / n_pts
                mod = 1.0 + 0.11 * math.cos(8.0 * ang) + 0.03 * math.cos(16.0 * ang)
                pts.append((cx + r * 1.48 * mod * math.cos(ang), cy + r * 0.86 * mod * math.sin(ang)))
            draw.polygon(pts, fill=col + (255,))

        for sign in (-1, 1):
            px = cx + sign * 316
            draw.ellipse([px - 36, cy - 24, px + 36, cy + 24], fill=indigo + (255,), outline=sand + (255,), width=3)
            draw.ellipse([px - 10, cy - 10, px + 10, cy + 10], fill=ochre + (255,))

        arr = np.array(img, dtype=np.float32)
        arr[:, :, :3] = cv2.GaussianBlur(arr[:, :, :3], (0, 0), sigmaX=0.95, sigmaY=0.95)
        rng = np.random.default_rng(77)
        wx = np.sin(np.arange(w)[None, :, None] * (2 * math.pi / 3.0)) * 4.2
        wy = np.sin(np.arange(h)[:, None, None] * (2 * math.pi / 3.0)) * 4.2
        abrash = cv2.GaussianBlur(rng.normal(0, 12.0, (h // 16, w // 16, 1)).astype(np.float32), (0, 0), 2.5)
        abrash_full = cv2.resize(abrash, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        grain = rng.normal(0, 4.8, (h, w, 1)).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx / w - 0.5) * 2.0, (yy / h - 0.5) * 2.0
        patina = 1.04 - 0.14 * (u * u + v * v)
        arr[:, :, :3] = np.clip((arr[:, :, :3] + wx + wy + abrash_full + grain) * patina[:, :, None], 0, 255)
        return arr.astype(np.uint8)

    def _draw_painterly_leaf(
        self,
        canvas: Image.Image,
        sx0: float,
        sy0: float,
        angle_deg: float,
        length: float,
        width_r: float,
        curve_off: float,
        base_col: Tuple[int, int, int],
        lit: float = 1.0,
        monstera_splits: bool = False,
    ) -> None:
        """Botanical leaf with organic silhouette, optional Monstera fenestration slits & directional shading."""
        ang = math.radians(angle_deg)
        ex = sx0 + length * math.cos(ang)
        ey = sy0 + length * math.sin(ang)
        nx, ny = -math.sin(ang), math.cos(ang)

        pts_l, pts_r = [], []
        steps = 28
        for i in range(steps + 1):
            u = i / steps
            mid_x = sx0 + (ex - sx0) * u + nx * curve_off * math.sin(math.pi * u)
            mid_y = sy0 + (ey - sy0) * u + ny * curve_off * math.sin(math.pi * u)
            if monstera_splits:
                w_u = width_r * (math.sin(math.pi * (u ** 0.48)) ** 0.80) * (1.18 - 0.28 * u)
                split_l = 1.0 - 0.62 * (math.exp(-((u - 0.36) / 0.045) ** 2) + math.exp(-((u - 0.62) / 0.045) ** 2))
                split_r = 1.0 - 0.62 * (math.exp(-((u - 0.44) / 0.045) ** 2) + math.exp(-((u - 0.70) / 0.045) ** 2))
                pts_l.append((mid_x + nx * w_u * split_l, mid_y + ny * w_u * split_l))
                pts_r.append((mid_x - nx * w_u * split_r, mid_y - ny * w_u * split_r))
            else:
                w_u = width_r * (math.sin(math.pi * (u ** 0.62)) ** 0.84) * (1.0 + 0.09 * math.sin(u * math.pi * 2.0))
                pts_l.append((mid_x + nx * w_u, mid_y + ny * w_u))
                pts_r.append((mid_x - nx * w_u, mid_y - ny * w_u))
        poly = pts_l + list(reversed(pts_r))

        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        bx0, by0 = max(0, int(math.floor(min(xs))) - 3), max(0, int(math.floor(min(ys))) - 3)
        bx1, by1 = min(canvas.width, int(math.ceil(max(xs))) + 4), min(canvas.height, int(math.ceil(max(ys))) + 4)
        if bx1 <= bx0 or by1 <= by0:
            return

        lw, lh = bx1 - bx0, by1 - by0
        local_poly = [(px - bx0, py - by0) for px, py in poly]
        mask_img = Image.new("L", (lw, lh), 0)
        ImageDraw.Draw(mask_img).polygon(local_poly, fill=255)
        mask = cv2.GaussianBlur(np.array(mask_img, dtype=np.float32) / 255.0, (0, 0), 0.7)

        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        proj = ((xx - sx0) * math.cos(ang) + (yy - sy0) * math.sin(ang)) / max(1.0, length)
        lat = ((xx - sx0) * nx + (yy - sy0) * ny) / max(1.0, width_r)
        shade = (0.74 + 0.32 * np.clip(proj, 0, 1) + 0.16 * np.clip(-lat, -1, 1) - 0.08 * np.exp(-lat * lat * 12.0)) * lit

        leaf_rgba = np.zeros((lh, lw, 4), dtype=np.uint8)
        leaf_rgba[:, :, 0] = np.clip(base_col[0] * shade + 14 * np.clip(proj, 0, 1), 0, 255).astype(np.uint8)
        leaf_rgba[:, :, 1] = np.clip(base_col[1] * shade + 18 * np.clip(proj, 0, 1), 0, 255).astype(np.uint8)
        leaf_rgba[:, :, 2] = np.clip(base_col[2] * shade, 0, 255).astype(np.uint8)
        leaf_rgba[:, :, 3] = np.clip(mask * 255.0, 0, 255).astype(np.uint8)

        leaf_pil = Image.fromarray(leaf_rgba, mode="RGBA")
        dr = ImageDraw.Draw(leaf_pil)
        mid_pts = []
        for i in range(0, steps + 1, 2):
            u = i / steps
            mx = sx0 + (ex - sx0) * u + nx * curve_off * math.sin(math.pi * u) - bx0
            my = sy0 + (ey - sy0) * u + ny * curve_off * math.sin(math.pi * u) - by0
            mid_pts.append((mx, my))
        vein_col = (min(255, int(base_col[0] * 1.24)), min(255, int(base_col[1] * 1.20)), min(255, int(base_col[2] * 1.16)), 115)
        if len(mid_pts) >= 2:
            dr.line(mid_pts, fill=vein_col, width=max(1, int(round(width_r * 0.05))))
        canvas.alpha_composite(leaf_pil, (bx0, by0))

    def _build_left_foliage_bgra(self) -> np.ndarray:
        """Lush asymmetrical fenestrated Monstera Deliciosa plant in floor planter."""
        s = 2
        cw, ch = int(round(260 * self.sx * s)), int(round(440 * self.sy * s))
        img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)

        def sx(v): return v * self.sx * s
        def sy(v): return v * self.sy * s

        pot_cx, pot_top = sx(80), sy(332)
        stem_specs = [
            (pot_cx - sx(42), pot_top - sy(92), -140, sx(88), sx(38), -sx(14), (36, 76, 42), 0.82, True),
            (pot_cx + sx(46), pot_top - sy(88), -48, sx(86), sx(38), sx(14), (40, 84, 46), 0.86, True),
            (pot_cx - sx(10), pot_top - sy(146), -104, sx(104), sx(46), sx(12), (48, 102, 54), 0.96, True),
            (pot_cx + sx(24), pot_top - sy(126), -66, sx(98), sx(42), -sx(12), (54, 112, 60), 1.02, True),
            (pot_cx - sx(34), pot_top - sy(54), -154, sx(78), sx(34), sx(10), (60, 122, 66), 1.04, False),
            (pot_cx + sx(6), pot_top - sy(92), -86, sx(94), sx(42), -sx(10), (66, 132, 72), 1.10, True),
            (pot_cx + sx(30), pot_top - sy(44), -36, sx(72), sx(30), -sx(8), (64, 128, 70), 1.08, False),
        ]
        for ex, ey, ang, ln, wr, crv, col, lit, m_spl in stem_specs:
            dr.line([(pot_cx, pot_top + sy(6)), ((pot_cx + ex) * 0.5, (pot_top + ey) * 0.5 + sy(8)), (ex, ey)],
                    fill=(58, 82, 46, 255), width=max(2, int(sx(4))))
            self._draw_painterly_leaf(img, ex, ey, ang, ln, wr, crv, col, lit=lit, monstera_splits=m_spl)

        down = img.resize((int(round(260 * self.sx)), int(round(440 * self.sy))), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(down), cv2.COLOR_RGBA2BGRA)

    def _build_right_foliage_bgra(self) -> np.ndarray:
        """Lush layered indoor tropical Ficus/Palm fronds in right planter."""
        s = 2
        cw, ch = int(round(260 * self.sx * s)), int(round(440 * self.sy * s))
        img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)

        def sx(v): return v * self.sx * s
        def sy(v): return v * self.sy * s

        pot_cx, pot_top = sx(184), sy(334)
        leaf_specs = [
            (pot_cx - sx(38), pot_top - sy(88), -128, sx(108), sx(28), sx(14), (36, 78, 44), 0.84),
            (pot_cx + sx(28), pot_top - sy(110), -62, sx(112), sx(30), -sx(14), (44, 92, 52), 0.90),
            (pot_cx - sx(6), pot_top - sy(138), -94, sx(122), sx(32), sx(10), (54, 110, 60), 1.00),
            (pot_cx - sx(48), pot_top - sy(52), -148, sx(88), sx(24), -sx(10), (50, 104, 56), 0.96),
            (pot_cx + sx(16), pot_top - sy(82), -76, sx(108), sx(30), -sx(10), (64, 128, 70), 1.08),
            (pot_cx - sx(16), pot_top - sy(68), -114, sx(96), sx(28), sx(10), (68, 136, 74), 1.10),
            (pot_cx + sx(38), pot_top - sy(48), -44, sx(80), sx(24), sx(8), (62, 124, 68), 1.04),
            (pot_cx - sx(24), pot_top - sy(38), -136, sx(68), sx(22), sx(8), (72, 142, 78), 1.12),
        ]
        for ex, ey, ang, ln, wr, crv, col, lit in leaf_specs:
            dr.line([(pot_cx, pot_top + sy(6)), ((pot_cx + ex) * 0.5, (pot_top + ey) * 0.5 + sy(8)), (ex, ey)],
                    fill=(58, 82, 46, 255), width=max(2, int(sx(3.5))))
            self._draw_painterly_leaf(img, ex, ey, ang, ln, wr, crv, col, lit=lit, monstera_splits=False)

        down = img.resize((int(round(260 * self.sx)), int(round(440 * self.sy))), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(down), cv2.COLOR_RGBA2BGRA)

    def _build_3d_woofer_sprite(self, diameter: int) -> np.ndarray:
        s = 2
        d = max(28, diameter * s)
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        cx = (d - 1) * 0.5
        dx, dy = (xx - cx) / (d * 0.5), (yy - cx) / (d * 0.5)
        r = np.sqrt(dx * dx + dy * dy)
        light = np.clip(0.85 - 0.34 * dx - 0.42 * dy, 0.38, 1.35)

        out = np.zeros((d, d, 4), dtype=np.float32)
        sur = (r <= 0.98) & (r > 0.76)
        sur_curve = np.sin(np.clip((r - 0.76) / 0.22, 0, 1) * math.pi)
        sur_col = 28.0 + 34.0 * sur_curve * light

        cone = (r <= 0.76) & (r > 0.30)
        cone_t = np.clip((r - 0.30) / 0.46, 0, 1)
        kevlar_weave = 1.0 + 0.04 * np.sin(r * 75.0) * np.cos(np.arctan2(dy, dx) * 24.0)
        cone_shade = (0.68 + 0.38 * cone_t) * light * kevlar_weave

        cap = r <= 0.30
        cap_dome = np.sqrt(np.clip(1.0 - (r / 0.30) ** 2, 0, 1))
        cap_spec = np.exp(-(((dx + 0.10) ** 2 + (dy + 0.12) ** 2) / 0.012)) * 95.0
        cap_col = 24.0 + 26.0 * cap_dome * light + cap_spec

        for mask_c, col_arr in [
            (sur, np.stack([sur_col * 1.04, sur_col * 1.0, sur_col * 0.98], axis=-1)),
            (cone, np.stack([52 * cone_shade, 106 * cone_shade, 174 * cone_shade], axis=-1)),
            (cap, np.stack([cap_col * 1.06, cap_col * 1.0, cap_col * 0.96], axis=-1)),
        ]:
            out[mask_c, :3] = col_arr[mask_c]

        out[:, :, 3] = np.clip((0.99 - r) / 0.04, 0.0, 1.0) * 255.0
        return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (diameter, diameter), interpolation=cv2.INTER_AREA)

    def _build_static_studio_bgra(self) -> np.ndarray:
        s = 2
        W, H = self.w * s, self.h * s
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        def sx(v): return v * self.sx * s
        def sy(v): return v * self.sy * s

        # 1. Satin Walnut Hardwood Floor (y = 858 .. H)
        floor_y = int(round(sy(858)))
        floor_h = H - floor_y
        floor_tex = _tex_walnut_wood(W, floor_h, base_rgb=(64, 42, 27), horizontal=True, seed=5)
        yy_f, xx_f = np.mgrid[0:floor_h, 0:W].astype(np.float32)
        plank_rows = [0, int(sy(32)), int(sy(70)), int(sy(116)), int(sy(172))]
        for r_idx in range(len(plank_rows) - 1):
            y_a, y_b = plank_rows[r_idx], min(floor_h, plank_rows[r_idx + 1])
            tint = 0.94 + 0.08 * ((r_idx * 7) % 3)
            floor_tex[y_a:y_b, :, :3] = np.clip(floor_tex[y_a:y_b, :, :3].astype(np.float32) * tint, 0, 255).astype(np.uint8)
            if y_a > 0:
                floor_tex[max(0, y_a - 2) : y_a + 1, :, :3] = (floor_tex[max(0, y_a - 2) : y_a + 1, :, :3].astype(np.float32) * 0.58).astype(np.uint8)
        u_f = xx_f / W
        v_f = yy_f / max(1.0, floor_h)
        lamp_pool = 1.0 + 0.30 * np.exp(-((u_f - 0.91) / 0.13) ** 2 - ((v_f - 0.35) / 0.45) ** 2)
        sill_ao = 0.70 + 0.30 * np.clip(v_f * 4.5, 0, 1)
        floor_tex[:, :, :3] = np.clip(floor_tex[:, :, :3].astype(np.float32) * lamp_pool[:, :, None] * sill_ao[:, :, None], 0, 255).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(floor_tex, mode="RGBA"), (0, floor_y))

        # 2. Low-Profile Architectural Window Sill (y = 844 .. 860)
        sill_tex = _tex_walnut_wood(W, int(round(sy(16))), base_rgb=(84, 54, 34), horizontal=True, seed=9)
        _paste_rounded_texture(canvas, 0, int(round(sy(844))), sill_tex, 0, rim_highlight=True)

        # Soft optical Edison fairy lights along ceiling curve
        draw = ImageDraw.Draw(canvas)
        wire_pts = [(W * (k / 80.0), sy(8 + 20 * (4.0 * (k / 80.0) * (1.0 - k / 80.0)))) for k in range(81)]
        draw.line(wire_pts, fill=(32, 26, 22, 165), width=max(2, int(sy(2))))

        for bx in [190, 480, 795, 1125, 1440, 1730]:
            u = bx / 1920.0
            top_y = sy(8 + 20 * (4.0 * u * (1.0 - u)))
            by = sy(28.0 + 22.0 * (1.0 - ((bx - 960.0) / 960.0) ** 2))
            px, py = sx(bx), by
            draw.line([(px, top_y), (px, py - sy(12))], fill=(34, 28, 24, 195), width=max(2, int(sx(2))))
            draw.rounded_rectangle([px - sx(4), py - sy(14), px + sx(4), py - sy(6)], radius=int(sx(2)), fill=(142, 108, 54, 245))
            b_sz = int(round(sx(26)))
            yy_b, xx_b = np.mgrid[0:b_sz, 0:b_sz].astype(np.float32)
            rb = np.sqrt((xx_b - b_sz * 0.5) ** 2 + (yy_b - b_sz * 0.5) ** 2) / (b_sz * 0.45)
            bulb_a = np.clip(1.0 - rb, 0, 1) ** 1.6
            core = np.exp(-rb * rb * 6.5)
            b_arr = np.zeros((b_sz, b_sz, 4), dtype=np.uint8)
            b_arr[:, :, 0] = np.clip(255 * (0.9 + 0.1 * core), 0, 255).astype(np.uint8)
            b_arr[:, :, 1] = np.clip(212 + 43 * core, 0, 255).astype(np.uint8)
            b_arr[:, :, 2] = np.clip(138 + 110 * core, 0, 255).astype(np.uint8)
            b_arr[:, :, 3] = np.clip(bulb_a * 235, 0, 255).astype(np.uint8)
            canvas.alpha_composite(Image.fromarray(b_arr, mode="RGBA"), (int(round(px - b_sz * 0.5)), int(round(py - b_sz * 0.3))))

        # 3. Heirloom Woven Persian Rug (y = 868 .. 1076)
        rug_raw = self._build_heirloom_persian_rug_rgba(1440, 720)
        rh, rw = rug_raw.shape[:2]
        src_pts = np.float32([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]])
        dst_pts = np.float32([
            [sx(275), sy(868)],
            [sx(1645), sy(868)],
            [sx(1815), sy(1076)],
            [sx(105), sy(1076)],
        ])
        mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_rug = cv2.warpPerspective(rug_raw, mat, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        rug_img = Image.fromarray(warped_rug, mode="RGBA")
        f_draw = ImageDraw.Draw(rug_img)
        rng_f = np.random.default_rng(108)
        for i in range(96):
            u = i / 95.0
            jitter_l = float(rng_f.uniform(-3.0, 3.0))
            jitter_r = float(rng_f.uniform(-3.0, 3.0))
            lx = sx(275) + (sx(105) - sx(275)) * u
            ly = sy(868) + (sy(1076) - sy(868)) * u
            rx = sx(1645) + (sx(1815) - sx(1645)) * u
            ry = sy(868) + (sy(1076) - sy(868)) * u
            t_len = sx(13 + rng_f.uniform(0, 5))
            f_draw.line([(lx - t_len, ly + jitter_l), (lx, ly)], fill=(216, 204, 178, 175), width=max(1, int(sy(1.8))))
            f_draw.line([(rx, ry), (rx + t_len, ry + jitter_r)], fill=(216, 204, 178, 175), width=max(1, int(sy(1.8))))

        sh_rug = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(sh_rug).polygon([(sx(96), sy(1079)), (sx(1824), sy(1079)), (sx(1652), sy(869)), (sx(268), sy(869))], fill=(14, 9, 6, 120))
        canvas = Image.alpha_composite(canvas, sh_rug)
        canvas = Image.alpha_composite(canvas, rug_img)

        # 4. Warm Translucent Pleated Linen Floor Lamp (x = 1824)
        lamp_x = sx(1824)
        _draw_soft_shadow(canvas, lamp_x, sy(944), sx(44), sy(13), strength=0.52)
        draw = ImageDraw.Draw(canvas)
        draw.ellipse([lamp_x - sx(30), sy(926), lamp_x + sx(30), sy(946)], fill=(124, 98, 56, 255))
        draw.ellipse([lamp_x - sx(24), sy(928), lamp_x + sx(18), sy(940)], fill=(168, 134, 78, 255))
        draw.rectangle([lamp_x - sx(3.5), sy(518), lamp_x + sx(3.5), sy(934)], fill=(158, 124, 72, 255))
        draw.line([(lamp_x - sx(1.5), sy(520)), (lamp_x - sx(1.5), sy(934))], fill=(214, 178, 114, 220), width=max(1, int(sx(2))))

        sh_w, sh_h = int(round(sx(138))), int(round(sy(96)))
        sh_arr = np.zeros((sh_h, sh_w, 4), dtype=np.uint8)
        yy_s, xx_s = np.mgrid[0:sh_h, 0:sh_w].astype(np.float32)
        us = (xx_s / max(1.0, sh_w) - 0.5) * 2.0
        vs = (yy_s / max(1.0, sh_h) - 0.52) * 2.0
        glow_s = np.exp(-(us * us * 0.72 + vs * vs * 0.90))
        pleats = np.sin(xx_s * 0.95) * 4.5 + np.cos(yy_s * 0.8) * 1.2
        sh_arr[:, :, 0] = np.clip(218 + 37 * glow_s + pleats, 0, 255).astype(np.uint8)
        sh_arr[:, :, 1] = np.clip(178 + 64 * glow_s + pleats, 0, 255).astype(np.uint8)
        sh_arr[:, :, 2] = np.clip(114 + 82 * glow_s + pleats, 0, 255).astype(np.uint8)
        sh_arr[:, :, 3] = 248
        sh_pil = Image.fromarray(sh_arr, mode="RGBA")
        sh_mask = Image.new("L", (sh_w, sh_h), 0)
        ImageDraw.Draw(sh_mask).polygon([(sh_w * 0.16, 0), (sh_w * 0.84, 0), (sh_w - 1, sh_h - 1), (0, sh_h - 1)], fill=255)
        sh_pil.putalpha(sh_mask)
        canvas.alpha_composite(sh_pil, (int(round(lamp_x - sh_w * 0.5)), int(round(sy(426)))))

        # 5. Reference Studio Monitors (x = 326 & x = 1594)
        self._draw_3d_monitor_speaker(canvas, sx(326), sy(714), sx, sy, inward_dir=1)
        self._draw_3d_monitor_speaker(canvas, sx(1594), sy(714), sx, sy, inward_dir=-1)

        # 6. Boutique Tweed Tube Guitar Amp (x = 128..286, y = 756..962)
        self._draw_boutique_guitar_amp(canvas, sx(128), sy(756), sx(158), sy(206), sx, sy)

        # 7. Audiophile 3D-Perspective Turntable + Brushed-Silver Receiver (x = 1626..1804, y = 724..964)
        self._draw_audiophile_hifi_stack(canvas, sx(1626), sy(724), sx(178), sy(240), sx, sy)

        # 8. Sculptural Fluted Stoneware Planters (x = 80 & x = 1844)
        self._draw_3d_planter(canvas, sx(80), sy(792), sx(86), sy(94), sy(946), sx, sy)
        self._draw_3d_planter(canvas, sx(1844), sy(794), sx(86), sy(94), sy(948), sx, sy)

        down = canvas.resize((self.w, self.h), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(down), cv2.COLOR_RGBA2BGRA)

    def _draw_3d_monitor_speaker(self, canvas: Image.Image, cx: float, woofer_cy: float, sx, sy, inward_dir: int) -> None:
        _draw_soft_shadow(canvas, cx, sy(920), sx(62), sy(16), strength=0.62)

        draw = ImageDraw.Draw(canvas)
        draw.polygon([(cx - sx(46), sy(920)), (cx + sx(46), sy(920)), (cx + sx(30), sy(896)), (cx - sx(30), sy(896))],
                     fill=(36, 36, 40, 255))
        draw.line([(cx - sx(30), sy(897)), (cx + sx(30), sy(897))], fill=(72, 72, 78, 220), width=max(1, int(sy(2))))
        draw.rectangle([cx - sx(8.5), sy(780), cx + sx(8.5), sy(898)], fill=(36, 36, 40, 255))
        draw.line([(cx - sx(3.5), sy(782)), (cx - sx(3.5), sy(896))], fill=(78, 78, 86, 210), width=max(2, int(sx(3))))
        draw.rectangle([cx - sx(56), sy(770), cx + sx(56), sy(782)], fill=(26, 26, 30, 255))

        cab_x0, cab_y0 = int(round(cx - sx(60))), int(round(sy(582)))
        cab_w, cab_h = int(round(sx(120))), int(round(sy(190)))
        walnut = _tex_walnut_wood(cab_w, cab_h, base_rgb=(86, 54, 34), horizontal=False, seed=41)
        _paste_rounded_texture(canvas, cab_x0, cab_y0, walnut, int(sx(12)), rim_highlight=True)

        baf_x0, baf_y0 = cab_x0 + int(round(sx(9))), cab_y0 + int(round(sy(8)))
        baf_w, baf_h = cab_w - int(round(sx(18))), cab_h - int(round(sy(16)))
        baf_arr = np.zeros((baf_h, baf_w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[0:baf_h, 0:baf_w].astype(np.float32)
        shade = 34.0 - 8.0 * (yy / max(1, baf_h)) - 4.0 * (xx / max(1, baf_w))
        baf_arr[:, :, 0] = np.clip(shade, 0, 255).astype(np.uint8)
        baf_arr[:, :, 1] = np.clip(shade, 0, 255).astype(np.uint8)
        baf_arr[:, :, 2] = np.clip(shade + 3, 0, 255).astype(np.uint8)
        baf_arr[:, :, 3] = 255
        _paste_rounded_texture(canvas, baf_x0, baf_y0, baf_arr, int(sx(8)), rim_highlight=True)

        draw = ImageDraw.Draw(canvas)
        tw_y = sy(628)
        draw.ellipse([cx - sx(23), tw_y - sy(23), cx + sx(23), tw_y + sy(23)], fill=(48, 48, 54, 255))
        draw.ellipse([cx - sx(19), tw_y - sy(19), cx + sx(19), tw_y + sy(19)], fill=(32, 32, 36, 255))
        draw.ellipse([cx - sx(11), tw_y - sy(11), cx + sx(11), tw_y + sy(11)], fill=(18, 18, 22, 255))
        draw.ellipse([cx - sx(5), tw_y - sy(6), cx + sx(1), tw_y], fill=(165, 170, 185, 185))
        draw.ellipse([cx - sx(44), woofer_cy - sy(44), cx + sx(44), woofer_cy + sy(44)], fill=(12, 12, 16, 255))
        led_x = cx + inward_dir * sx(32)
        draw.ellipse([led_x - sx(3.5), sy(752) - sy(3.5), led_x + sx(3.5), sy(752) + sy(3.5)], fill=(102, 245, 182, 255))

    def _draw_boutique_guitar_amp(self, canvas: Image.Image, x: float, y: float, w: float, h: float, sx, sy) -> None:
        _draw_soft_shadow(canvas, x + w * 0.5, y + h + sy(2), w * 0.58, sy(17), strength=0.65)

        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([x + w * 0.28, y - sy(11), x + w * 0.72, y + sy(5)], radius=int(sx(5)), fill=(46, 28, 18, 255))

        cab_tex = _tex_walnut_wood(int(round(w)), int(round(h)), base_rgb=(54, 36, 26), horizontal=True, seed=51)
        _paste_rounded_texture(canvas, int(round(x)), int(round(y)), cab_tex, int(sx(12)), rim_highlight=True)

        # Antique brass corner protectors
        draw = ImageDraw.Draw(canvas)
        for cx_p, cy_p, dx_p, dy_p in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
            draw.polygon([(cx_p, cy_p), (cx_p + dx_p * sx(14), cy_p), (cx_p, cy_p + dy_p * sy(14))], fill=(154, 122, 68, 220))

        # Brushed brass faceplate with recessed shadow
        fp_x, fp_y = int(round(x + sx(10))), int(round(y + sy(10)))
        fp_w, fp_h = int(round(w - sx(20))), int(round(sy(36)))
        brass = _tex_brushed_metal(fp_w, fp_h, base_rgb=(188, 152, 82), seed=52)
        _paste_rounded_texture(canvas, fp_x, fp_y, brass, int(sx(4)), rim_highlight=True)

        # 3D Machined vintage knobs
        for idx_k, kx_u in enumerate([0.25, 0.39, 0.53, 0.67, 0.81]):
            _draw_3d_metallic_knob(canvas, x + w * kx_u, y + sy(28), sx(6.5), angle_deg=-55 + idx_k * 28, dark=True)

        # Glowing ruby pilot jewel
        draw = ImageDraw.Draw(canvas)
        jx, jy = x + w * 0.13, y + sy(28)
        draw.ellipse([jx - sx(8), jy - sy(8), jx + sx(8), jy + sy(8)], fill=(255, 76, 58, 95))
        draw.ellipse([jx - sx(5.5), jy - sy(5.5), jx + sx(5.5), jy + sy(5.5)], fill=(255, 86, 62, 255))
        draw.ellipse([jx - sx(2.5), jy - sy(2.5), jx + sx(1), jy + sx(1)], fill=(255, 228, 206, 245))

        # Tweed speaker grille with cream piping trim
        gx, gy = int(round(x + sx(11))), int(round(y + sy(52)))
        gw, gh = int(round(w - sx(22))), int(round(h - sy(62)))
        draw.rounded_rectangle([gx - 2, gy - 2, gx + gw + 2, gy + gh + 2], radius=int(sx(7)), outline=(218, 198, 162, 165), width=max(1, int(sx(2))))
        tweed = _tex_tweed_grille(gw, gh)
        _paste_rounded_texture(canvas, gx, gy, tweed, int(sx(6)), rim_highlight=False)

    def _draw_audiophile_hifi_stack(self, canvas: Image.Image, x: float, y: float, w: float, h: float, sx, sy) -> None:
        _draw_soft_shadow(canvas, x + w * 0.5, y + h + sy(2), w * 0.58, sy(17), strength=0.65)

        # 1. Walnut Turntable Plinth with subtle 3D top deck plane
        tt_x, tt_y = int(round(x + sx(6))), int(round(y + sy(32)))
        tt_w, tt_h = int(round(w - sx(12))), int(round(sy(40)))
        plinth_tex = _tex_walnut_wood(tt_w, tt_h, base_rgb=(96, 60, 36), horizontal=True, seed=61)
        _paste_rounded_texture(canvas, tt_x, tt_y, plinth_tex, int(sx(6)), rim_highlight=True)

        draw = ImageDraw.Draw(canvas)
        draw.polygon([(tt_x + sx(6), tt_y), (tt_x + tt_w - sx(6), tt_y), (tt_x + tt_w - sx(14), tt_y - sy(14)), (tt_x + sx(14), tt_y - sy(14))],
                     fill=(76, 46, 28, 255))

        # Machined aluminum platter + dotted strobe edge + grooved vinyl LP
        px0, py0, px1, py1 = x + sx(18), y + sy(12), x + sx(128), y + sy(34)
        draw.ellipse([px0, py0 + sy(3), px1, py1 + sy(3)], fill=(148, 146, 142, 255))
        for k in range(18):
            dot_x = px0 + (px1 - px0) * (0.08 + 0.84 * (k / 17.0))
            draw.point((dot_x, py1 + sy(1.5)), fill=(224, 222, 218, 230))
        draw.ellipse([px0, py0, px1, py1], fill=(22, 22, 26, 255))
        draw.ellipse([px0 + sx(8), py0 + sy(2), px1 - sx(8), py1 - sy(2)], outline=(52, 52, 58, 175), width=1)
        draw.ellipse([x + sx(56), y + sy(18), x + sx(90), y + sy(27)], fill=(214, 130, 62, 255))
        draw.ellipse([x + sx(142), y + sy(10), x + sx(158), y + sy(22)], fill=(128, 128, 134, 255))
        draw.line([(x + sx(150), y + sy(16)), (x + sx(136), y + sy(21)), (x + sx(112), y + sy(25))], fill=(218, 220, 226, 255), width=max(2, int(sx(3))))

        # 2. Vintage Brushed-Silver Stereo Receiver Chassis
        amp_y = int(round(y + sy(74)))
        amp_h = int(round(h - sy(74)))
        amp_cab = _tex_walnut_wood(int(round(w)), amp_h, base_rgb=(82, 50, 32), horizontal=True, seed=62)
        _paste_rounded_texture(canvas, int(round(x)), amp_y, amp_cab, int(sx(10)), rim_highlight=True)

        fp_x, fp_y = int(round(x + sx(10))), int(round(amp_y + sy(12)))
        fp_w, fp_h = int(round(w - sx(20))), int(round(sy(90)))
        silver = _tex_brushed_metal(fp_w, fp_h, base_rgb=(208, 204, 196), seed=63)
        _paste_rounded_texture(canvas, fp_x, fp_y, silver, int(sx(5)), rim_highlight=True)

        # Warm glowing gradient analog VU meters with inner bezel shadow & red +dB arc
        for vx0 in [x + sx(17), x + sx(63)]:
            mw, mh = int(round(sx(40))), int(round(sy(42)))
            vx_i, vy_i = int(round(vx0)), int(round(amp_y + sy(20)))
            vu_arr = np.zeros((mh, mw, 4), dtype=np.uint8)
            yy_v, xx_v = np.mgrid[0:mh, 0:mw].astype(np.float32)
            uv = (xx_v / max(1.0, mw) - 0.5) * 2.0
            vv = (yy_v / max(1.0, mh) - 0.85)
            bulb = np.exp(-(uv * uv * 0.9 + vv * vv * 1.4))
            edge_ao = 1.0 - 0.22 * (yy_v < 3) - 0.14 * ((xx_v < 2) | (xx_v > mw - 3))
            vu_arr[:, :, 0] = np.clip((232 + 23 * bulb) * edge_ao, 0, 255).astype(np.uint8)
            vu_arr[:, :, 1] = np.clip((184 + 48 * bulb) * edge_ao, 0, 255).astype(np.uint8)
            vu_arr[:, :, 2] = np.clip((106 + 56 * bulb) * edge_ao, 0, 255).astype(np.uint8)
            vu_arr[:, :, 3] = 255
            _paste_rounded_texture(canvas, vx_i, vy_i, vu_arr, int(sx(4)), rim_highlight=False)

            draw = ImageDraw.Draw(canvas)
            vcx, vcy = vx0 + mw * 0.5, vy_i + mh - sy(4)
            draw.arc([vcx - sx(15), vcy - sy(23), vcx + sx(15), vcy + sy(11)], 215, 295, fill=(76, 56, 36, 180), width=1)
            draw.arc([vcx - sx(15), vcy - sy(23), vcx + sx(15), vcy + sy(11)], 295, 325, fill=(192, 54, 42, 220), width=2)

        # 3D Machined Aluminum Volume Dial + Tone Knobs
        _draw_3d_metallic_knob(canvas, x + sx(141), amp_y + sy(40), sx(15), angle_deg=35, dark=False)
        for idx_k, kx in enumerate([x + sx(28), x + sx(54), x + sx(80), x + sx(106)]):
            _draw_3d_metallic_knob(canvas, kx, amp_y + sy(79), sx(5.5), angle_deg=-30 + idx_k * 22, dark=False)

        # Smoked Glass Tube Window with glowing glass vacuum tubes
        draw = ImageDraw.Draw(canvas)
        win_x0, win_y0, win_x1, win_y1 = x + sx(12), amp_y + sy(108), x + w - sx(12), y + h - sy(12)
        draw.rounded_rectangle([win_x0, win_y0, win_x1, win_y1], radius=int(sx(6)), fill=(22, 18, 16, 255))
        for tx in [x + sx(42), x + sx(74), x + sx(106), x + sx(138)]:
            draw.ellipse([tx - sx(11), amp_y + sy(117), tx + sx(11), amp_y + sy(143)], fill=(255, 138, 52, 68))
            draw.rounded_rectangle([tx - sx(5.5), amp_y + sy(116), tx + sx(5.5), amp_y + sy(142)], radius=int(sx(5)), fill=(58, 46, 42, 220), outline=(140, 128, 118, 120), width=1)
            draw.rectangle([tx - sx(2), amp_y + sy(124), tx + sx(2), amp_y + sy(137)], fill=(255, 198, 118, 255))
            draw.ellipse([tx - sx(1.5), amp_y + sy(128), tx + sx(1.5), amp_y + sy(133)], fill=(255, 246, 212, 255))

    def _draw_3d_planter(self, canvas: Image.Image, cx: float, top_y: float, w: float, h: float, floor_y: float, sx, sy) -> None:
        _draw_soft_shadow(canvas, cx, floor_y + sy(2), w * 0.54, sy(15), strength=0.62)

        draw = ImageDraw.Draw(canvas)
        pot_bot = top_y + h
        stand_y = pot_bot - sy(6)
        for lx_off in [-w * 0.36, w * 0.36]:
            draw.line([(cx + lx_off, stand_y), (cx + lx_off * 1.15, floor_y)], fill=(78, 49, 30, 255), width=max(4, int(sx(8))))
        draw.line([(cx, stand_y), (cx, floor_y + sy(3))], fill=(62, 38, 22, 255), width=max(4, int(sx(7))))
        draw.rectangle([cx - w * 0.42, stand_y, cx + w * 0.42, stand_y + sy(8)], fill=(98, 62, 38, 255))

        # Fluted matte-stoneware terracotta planter with subtle glaze texture
        pw, ph = max(8, int(round(w))), max(8, int(round(h)))
        pot_arr = np.zeros((ph, pw, 4), dtype=np.uint8)
        yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
        up = (xx_p / max(1.0, pw) - 0.5) * 2.0
        cyl = 0.88 - 0.24 * up - 0.16 * (up ** 2) + 0.12 * np.exp(-((up + 0.35) / 0.22) ** 2)
        ribs = 1.0 + 0.03 * np.sin(yy_p * 0.45)
        pot_arr[:, :, 0] = np.clip(182 * cyl * ribs, 0, 255).astype(np.uint8)
        pot_arr[:, :, 1] = np.clip(102 * cyl * ribs, 0, 255).astype(np.uint8)
        pot_arr[:, :, 2] = np.clip(68 * cyl * ribs, 0, 255).astype(np.uint8)
        pot_arr[:, :, 3] = 255
        pot_pil = Image.fromarray(pot_arr, mode="RGBA")
        pmask = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(pmask).polygon([(pw * 0.05, 0), (pw * 0.95, 0), (pw * 0.84, ph - 1), (pw * 0.16, ph - 1)], fill=255)
        pot_pil.putalpha(pmask)
        canvas.alpha_composite(pot_pil, (int(round(cx - pw * 0.5)), int(round(top_y))))

        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([cx - w * 0.49, top_y - sy(7), cx + w * 0.49, top_y + sy(12)], radius=int(sx(5)), fill=(190, 110, 74, 255))
        draw.ellipse([cx - w * 0.40, top_y - sy(3), cx + w * 0.40, top_y + sy(6)], fill=(44, 30, 22, 255))

    def composite(
        self,
        frame_bgr: np.ndarray,
        t: float,
        bass: float,
        mid: float,
        high: float,
        palette: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        c_scale = 0.65 + 0.45 * (0.5 * mid + 0.5 * high)
        _additive_blend_roi(frame_bgr, self.ceiling_glow_bgr, 0, 0, c_scale)
        _additive_blend_roi(frame_bgr, self.lamp_glow_bgr, self.lamp_glow_pos[0], self.lamp_glow_pos[1], 0.72 + 0.32 * mid)

        for strip in self.static_strips:
            strip.blend_onto(frame_bgr)

        # Masked dynamic floor bounce (STRICTLY inside center rug/floor zone, never over amp grilles!)
        if palette is not None:
            bounce_col = (palette["ambient"] * 0.45 + palette["primary"] * 0.35 + np.array([60, 110, 140], dtype=np.float32) * 0.20)
            bounce_u8 = np.clip(self.floor_bounce_mask * bounce_col[None, None, :], 0, 255).astype(np.uint8)
            frame_bgr[self.floor_y0 :, :] = cv2.add(frame_bgr[self.floor_y0 :, :], bounce_u8)

        woofer_scale = 1.0 + 0.095 * (bass ** 1.15)
        ws = self.woofer_sprite
        nw = max(8, int(round(ws.shape[1] * woofer_scale)))
        nh = max(8, int(round(ws.shape[0] * woofer_scale)))
        scaled_woofer = cv2.resize(ws, (nw, nh), interpolation=cv2.INTER_LINEAR)
        for wx, wy in (self.left_woofer_center, self.right_woofer_center):
            _alpha_composite_roi(frame_bgr, scaled_woofer, wx - nw // 2, wy - nh // 2)

        if bass > 0.15:
            _additive_blend_roi(frame_bgr, self.tube_glow_bgr, self.tube_glow_pos[0], self.tube_glow_pos[1], 0.55 * bass)

        gx = self.tt_platter_center[0] + int(round(math.cos(t * 2.1) * self.tt_platter_rx * 0.45))
        gy = self.tt_platter_center[1]
        cv2.ellipse(frame_bgr, (gx, gy), (max(2, int(round(8 * self.sx))), max(1, int(round(2.5 * self.sy)))), 0, 0, 360, (170, 175, 190), -1, cv2.LINE_AA)

        for pivot, level in [(self.vu_left_pivot, mid * 0.85 + bass * 0.28), (self.vu_right_pivot, mid * 0.78 + high * 0.32)]:
            ang_rad = math.radians(-132.0 + 84.0 * np.clip(level, 0.0, 1.0))
            tip_x = int(round(pivot[0] + self.vu_radius * math.cos(ang_rad)))
            tip_y = int(round(pivot[1] + self.vu_radius * math.sin(ang_rad)))
            cv2.line(frame_bgr, pivot, (tip_x, tip_y), (44, 34, 48), max(1, int(round(1.8 * self.sx))), cv2.LINE_AA)
            cv2.circle(frame_bgr, pivot, max(2, int(round(2.5 * self.sx))), (44, 40, 42), -1, cv2.LINE_AA)

        sway_l = int(round(math.sin(t * 0.95) * 4.0 * self.sx))
        sway_r = int(round(math.sin(t * 0.90 + 1.4) * 4.0 * self.sx))
        self.left_foliage.blend_onto(frame_bgr, x=self.left_foliage.x + sway_l)
        self.right_foliage.blend_onto(frame_bgr, x=self.right_foliage.x + sway_r)


# ---------------------------------------------------------------------------
# Musical Notes & Ambient Motes Particle System
# ---------------------------------------------------------------------------

def _build_note_sprites(scale: float) -> List[np.ndarray]:
    sprites = []
    size = max(32, int(round(68 * scale)))
    s = 2
    d = size * s

    def finalize(pil_img: Image.Image) -> np.ndarray:
        return cv2.cvtColor(np.array(pil_img.resize((size, size), Image.Resampling.LANCZOS)), cv2.COLOR_RGBA2BGRA)

    img0 = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    dr0 = ImageDraw.Draw(img0)
    dr0.ellipse([d * 0.20, d * 0.58, d * 0.50, d * 0.80], fill=(255, 255, 255, 255))
    dr0.rectangle([d * 0.44, d * 0.18, d * 0.51, d * 0.70], fill=(255, 255, 255, 255))
    dr0.polygon([(d * 0.46, d * 0.18), (d * 0.74, d * 0.30), (d * 0.74, d * 0.42), (d * 0.46, d * 0.30)], fill=(255, 255, 255, 255))
    sprites.append(finalize(img0))

    img1 = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    dr1 = ImageDraw.Draw(img1)
    dr1.ellipse([d * 0.12, d * 0.62, d * 0.38, d * 0.82], fill=(255, 255, 255, 255))
    dr1.ellipse([d * 0.54, d * 0.54, d * 0.80, d * 0.74], fill=(255, 255, 255, 255))
    dr1.rectangle([d * 0.32, d * 0.22, d * 0.39, d * 0.72], fill=(255, 255, 255, 255))
    dr1.rectangle([d * 0.74, d * 0.14, d * 0.81, d * 0.64], fill=(255, 255, 255, 255))
    dr1.polygon([(d * 0.32, d * 0.20), (d * 0.81, d * 0.12), (d * 0.81, d * 0.25), (d * 0.32, d * 0.33)], fill=(255, 255, 255, 255))
    sprites.append(finalize(img1))

    img2 = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    dr2 = ImageDraw.Draw(img2)
    dr2.ellipse([d * 0.12, d * 0.62, d * 0.38, d * 0.82], fill=(255, 255, 255, 255))
    dr2.ellipse([d * 0.54, d * 0.56, d * 0.80, d * 0.76], fill=(255, 255, 255, 255))
    dr2.rectangle([d * 0.32, d * 0.20, d * 0.39, d * 0.72], fill=(255, 255, 255, 255))
    dr2.rectangle([d * 0.74, d * 0.14, d * 0.81, d * 0.66], fill=(255, 255, 255, 255))
    dr2.polygon([(d * 0.32, d * 0.18), (d * 0.81, d * 0.12), (d * 0.81, d * 0.22), (d * 0.32, d * 0.28)], fill=(255, 255, 255, 255))
    dr2.polygon([(d * 0.32, d * 0.32), (d * 0.81, d * 0.26), (d * 0.81, d * 0.36), (d * 0.32, d * 0.42)], fill=(255, 255, 255, 255))
    sprites.append(finalize(img2))

    return sprites


class StudioParticles:
    def __init__(self, width: int, height: int, emitters: List[Tuple[int, int, float]], mote_count: int = 44, note_rate: float = 1.0, seed: int = 2026):
        self.w = width
        self.h = height
        self.sx = width / 1920.0
        self.sy = height / 1080.0
        self.emitters = emitters
        self.note_sprites = _build_note_sprites(min(self.sx, self.sy))

        rng = np.random.default_rng(seed)
        self.n_slots = max(16, int(round(28 * note_rate)))
        self.note_period = rng.uniform(4.2, 6.2, self.n_slots)
        self.note_phase = rng.uniform(0.0, 1.0, self.n_slots) * self.note_period
        self.note_emitter_idx = rng.integers(0, len(emitters), self.n_slots)
        self.note_variant = rng.integers(0, len(self.note_sprites), self.n_slots)
        self.note_sway_freq = rng.uniform(1.4, 2.5, self.n_slots)
        self.note_sway_amp = rng.uniform(14.0, 30.0, self.n_slots)
        self.note_scale = rng.uniform(0.58, 1.02, self.n_slots)
        self.note_color_mix = rng.uniform(0.0, 1.0, self.n_slots)
        self.note_rise = rng.uniform(220.0, 420.0, self.n_slots)

        self.mote_count = mote_count
        self.mote_x0 = rng.uniform(0.04, 0.96, mote_count) * width
        self.mote_y0 = rng.uniform(0.08, 0.84, mote_count) * height
        self.mote_vy = rng.uniform(14.0, 34.0, mote_count) * self.sy
        self.mote_vx = rng.uniform(-9.0, 9.0, mote_count) * self.sx
        self.mote_r = rng.uniform(2.0, 4.4, mote_count) * min(self.sx, self.sy)
        self.mote_phase = rng.uniform(0.0, 2 * math.pi, mote_count)

        m_pad = max(6, int(round(13 * min(self.sx, self.sy))))
        d = 2 * m_pad + 1
        yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
        dist = np.sqrt((xx - m_pad) ** 2 + (yy - m_pad) ** 2) / max(1.0, m_pad)
        self._mote_falloff = (np.clip(1.0 - dist, 0.0, 1.0) ** 2.0)[:, :, None]
        self._mote_pad = m_pad

    def draw(self, frame_bgr: np.ndarray, t: float, song_progress: float, energy: float, palette: Dict[str, np.ndarray]) -> None:
        activity = 0.58 + 0.32 * song_progress + 0.30 * energy
        active_notes = min(self.n_slots, max(8, int(round(self.n_slots * min(1.0, activity)))))
        warm_gold = np.array([138.0, 214.0, 255.0], dtype=np.float32)

        for i in range(active_notes):
            period = float(self.note_period[i])
            age = ((t + float(self.note_phase[i])) % period) / period
            ex, ey, dir_bias = self.emitters[int(self.note_emitter_idx[i])]

            rise_dist = float(self.note_rise[i]) * (0.85 + 0.30 * energy) * self.sy
            cur_y = ey - age * rise_dist
            drift_x = dir_bias * age * 82.0 * self.sx + math.sin(age * math.pi * float(self.note_sway_freq[i]) + i) * float(self.note_sway_amp[i]) * self.sx
            cur_x = ex + drift_x

            alpha = _smoothstep(0.0, 0.14, age) * (1.0 - _smoothstep(0.60, 1.0, age))
            alpha *= min(1.0, 0.72 + 0.28 * energy)
            if alpha <= 0.04:
                continue

            mix_u = float(self.note_color_mix[i])
            if mix_u < 0.48:
                col = palette["primary"] * 0.78 + warm_gold * 0.22
            elif mix_u < 0.84:
                col = palette["secondary"] * 0.78 + warm_gold * 0.22
            else:
                col = palette["highlight"]

            spr = self.note_sprites[int(self.note_variant[i])]
            sc = float(self.note_scale[i]) * (0.88 + 0.22 * age)
            nw = max(10, int(round(spr.shape[1] * sc)))
            nh = max(10, int(round(spr.shape[0] * sc)))
            resized = cv2.resize(spr, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)

            px, py = int(round(cur_x)) - nw // 2, int(round(cur_y)) - nh // 2
            sh = resized.copy()
            sh[:, :, 0:3] = 28
            _alpha_composite_roi(frame_bgr, sh, px + 1, py + 2, opacity=alpha * 0.26)

            tinted = resized
            tinted[:, :, 0] = np.uint8(np.clip(col[0], 0, 255))
            tinted[:, :, 1] = np.uint8(np.clip(col[1], 0, 255))
            tinted[:, :, 2] = np.uint8(np.clip(col[2], 0, 255))
            _alpha_composite_roi(frame_bgr, tinted, px, py, opacity=alpha)

        active_motes = int(round(self.mote_count * (0.55 + 0.45 * song_progress)))
        col_m = warm_gold * 0.55 + palette["highlight"] * 0.45
        p = self._mote_pad
        for i in range(active_motes):
            mx = (self.mote_x0[i] + self.mote_vx[i] * t + 18.0 * self.sx * math.sin(t * 0.55 + self.mote_phase[i])) % self.w
            my = (self.mote_y0[i] - self.mote_vy[i] * t) % (self.h * 0.82)
            twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.1 + self.mote_phase[i]))
            m_alpha = twinkle * (0.30 + 0.32 * energy)
            x0, y0 = int(round(mx)), int(round(my))
            rx0, ry0 = max(0, x0 - p), max(0, y0 - p)
            rx1, ry1 = min(self.w, x0 + p + 1), min(self.h, y0 + p + 1)
            if rx0 < rx1 and ry0 < ry1:
                fx0, fy0 = rx0 - (x0 - p), ry0 - (y0 - p)
                fx1, fy1 = fx0 + (rx1 - rx0), fy0 + (ry1 - ry0)
                glow_u8 = np.clip(self._mote_falloff[fy0:fy1, fx0:fx1] * (col_m[None, None, :] * m_alpha), 0, 255).astype(np.uint8)
                frame_bgr[ry0:ry1, rx0:rx1] = cv2.add(frame_bgr[ry0:ry1, rx0:rx1], glow_u8)


# ---------------------------------------------------------------------------
# Fast Glyph Atlas for Zero-Latency Uniform Timers
# ---------------------------------------------------------------------------

class _TextGlyphAtlas:
    def __init__(self, font: ImageFont.ImageFont, chars: str, rgba_color: Tuple[int, int, int, int]):
        self.glyphs: Dict[str, Tuple[np.ndarray, int]] = {}
        probe = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
        bbox = font.getbbox("0123456789: /MIXTAPE")
        h = max(12, (bbox[3] - bbox[1]) + 8)
        y_off = -bbox[1] + 2

        for ch in chars:
            adv = max(1, int(math.ceil(probe.textlength(ch, font=font))))
            im = Image.new("RGBA", (adv + 4, h), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((1, y_off), ch, font=font, fill=rgba_color)
            bgra = cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA)
            self.glyphs[ch] = (bgra, adv)
        self.line_h = h

    def draw_text(self, dst_bgr: np.ndarray, text: str, x: int, y: int, right_align: bool = False) -> None:
        if right_align:
            total_w = sum(self.glyphs[c][1] for c in text if c in self.glyphs)
            cx = x - total_w
        else:
            cx = x
        for c in text:
            if c in self.glyphs:
                bgra, adv = self.glyphs[c]
                _alpha_composite_roi(dst_bgr, bgra, cx, y)
                cx += adv


# ---------------------------------------------------------------------------
# Spatial Modern Music Showcase (HUGE 340px Art + 76px Bold Title + 44px Artist + Blended EQ!)
# ---------------------------------------------------------------------------

class MusicDockRenderer:
    def __init__(self, width: int, height: int, config: VisualizerConfig):
        self.w = width
        self.h = height
        self.sx = width / 1920.0
        self.sy = height / 1080.0
        self.sc = min(self.sx, self.sy)
        self.cfg = config

        bold_path = _find_font(config.font_bold_path, kind="bold")
        reg_path = _find_font(config.font_regular_path, kind="regular")
        mono_path = _find_font(config.font_mono_path, kind="mono") or reg_path
        self.bold_path = bold_path
        self.reg_path = reg_path

        def load_f(path, size):
            sz = max(10, int(round(size * self.sc)))
            return ImageFont.truetype(path, sz) if path else ImageFont.load_default()

        self.font_badge = load_f(bold_path, 16)
        self.font_time = load_f(mono_path, 22)

        self.atlas_time = _TextGlyphAtlas(self.font_time, "0123456789:", (246, 243, 238, 234))
        self.atlas_time_dim = _TextGlyphAtlas(self.font_time, "0123456789:", (224, 220, 214, 198))
        self.atlas_mix = _TextGlyphAtlas(self.font_badge, "0123456789:/ MIXTAPE", (236, 232, 226, 210))

        # Spacious Hero Showcase Card (1048 x 376 -> leaves 50px clean clearance to speakers!)
        self.card_w = int(round(1048 * self.sx))
        self.card_h = int(round(376 * self.sy))
        self.rad = int(round(32 * self.sc))
        self.pad = int(round(44 * self.sc))

        m_pil = Image.new("L", (self.card_w * 2, self.card_h * 2), 0)
        ImageDraw.Draw(m_pil).rounded_rectangle([0, 0, self.card_w * 2 - 1, self.card_h * 2 - 1], radius=self.rad * 2, fill=255)
        mask_f = np.array(m_pil.resize((self.card_w, self.card_h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        self.mask_u16 = (mask_f[:, :, None] * 255.0).astype(np.uint16)

        sh_w, sh_h = self.card_w + 2 * self.pad, self.card_h + 2 * self.pad
        sh_pil = Image.new("L", (sh_w, sh_h), 0)
        off_y = int(round(14 * self.sy))
        ImageDraw.Draw(sh_pil).rounded_rectangle([self.pad, self.pad + off_y, self.pad + self.card_w - 1, self.pad + self.card_h - 1 + off_y], radius=self.rad, fill=255)
        sh_arr = np.array(sh_pil, dtype=np.float32) / 255.0
        sh_arr = cv2.GaussianBlur(sh_arr, (0, 0), sigmaX=max(6.0, 20.0 * self.sc), sigmaY=max(6.0, 20.0 * self.sc))
        self.sh_inv_u16 = ((1.0 - 0.34 * sh_arr[:, :, None]) * 256.0).astype(np.uint16)

        yy_g, xx_g = np.mgrid[0:self.card_h, 0:self.card_w].astype(np.float32)
        ug = xx_g / self.card_w
        vg = yy_g / self.card_h
        self.wash_p = np.exp(-((ug - 0.18) / 0.30) ** 2 - ((vg - 0.50) / 0.55) ** 2)[:, :, None] * 0.25
        self.wash_s = np.exp(-((ug - 0.78) / 0.36) ** 2 - ((vg - 0.65) / 0.55) ** 2)[:, :, None] * 0.14

        # HUGE Square Album Artwork: 340 x 340 px! (More than 3.1x pixel area of V5!)
        self.art_sz = int(round(340 * self.sc))
        self.art_rad = int(round(24 * self.sc))
        am_pil = Image.new("L", (self.art_sz * 2, self.art_sz * 2), 0)
        ImageDraw.Draw(am_pil).rounded_rectangle([0, 0, self.art_sz * 2 - 1, self.art_sz * 2 - 1], radius=self.art_rad * 2, fill=255)
        self.art_mask = am_pil.resize((self.art_sz, self.art_sz), Image.Resampling.LANCZOS)

        # Precompute soft Gaussian-blurred ambient shadow behind album artwork (NO hard sticker edge!)
        art_sh_pad = int(round(22 * self.sc))
        ash_d = self.art_sz + 2 * art_sh_pad
        ash_pil = Image.new("L", (ash_d, ash_d), 0)
        ImageDraw.Draw(ash_pil).rounded_rectangle([art_sh_pad, art_sh_pad + int(round(6 * self.sy)), art_sh_pad + self.art_sz - 1, art_sh_pad + self.art_sz - 1 + int(round(6 * self.sy))], radius=self.art_rad, fill=255)
        ash_arr = cv2.GaussianBlur(np.array(ash_pil, dtype=np.float32) / 255.0, (0, 0), sigmaX=max(4.0, 12.0 * self.sc))
        self.art_shadow_bgra = np.zeros((ash_d, ash_d, 4), dtype=np.uint8)
        self.art_shadow_bgra[:, :, 3] = np.clip(ash_arr * 125.0, 0, 255).astype(np.uint8)
        self.art_sh_pad = art_sh_pad

        self.art_x = int(round(18 * self.sx))
        self.art_y = (self.card_h - self.art_sz) // 2

        self.vinyl_sz = int(round(314 * self.sc))
        self.vinyl_base_bgra = self._build_vinyl_bgra(self.vinyl_sz) if self.cfg.show_vinyl_peek else None

        right_offset = int(round(92 * self.sx)) if self.cfg.show_vinyl_peek else int(round(34 * self.sx))
        self.tx = self.art_x + self.art_sz + right_offset
        self.tw = self.card_w - self.tx - int(round(32 * self.sx))

        self.prog_y = self.art_y + self.art_sz - int(round(46 * self.sy))
        self.prog_h = max(8, int(round(10 * self.sy)))
        self.time_y = self.prog_y + self.prog_h + int(round(10 * self.sy))

        self._static_cache_key = None
        self._static_card_bgra: Optional[np.ndarray] = None

        self.eq_w = int(round(984 * self.sx))
        self.eq_h = int(round(196 * self.sy))
        self.eq_base_y = int(round(154 * self.sy))
        n_bars = config.num_eq_bars
        slot_w = self.eq_w / float(n_bars)
        self.bar_w = max(5, int(round(slot_w * 0.56)))
        self.bar_xs = [int(round(i * slot_w + (slot_w - self.bar_w) * 0.5)) for i in range(n_bars)]
        self.edge_fades = [min(1.0, (i + 1) / 5.0) * min(1.0, (n_bars - i) / 5.0) for i in range(n_bars)]

        rad = max(2, self.bar_w // 2)
        self.cap_h = rad
        cap_pil = Image.new("L", (self.bar_w * 4, rad * 4), 0)
        ImageDraw.Draw(cap_pil).ellipse([0, 0, self.bar_w * 4 - 1, rad * 8 - 1], fill=255)
        self.cap_alpha = np.array(cap_pil.resize((self.bar_w, rad), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    def _load_font_size(self, kind: str, pt: float) -> ImageFont.ImageFont:
        path = self.bold_path if kind == "bold" else self.reg_path
        sz = max(12, int(round(pt * self.sc)))
        return ImageFont.truetype(path, sz) if path else ImageFont.load_default()

    def _build_vinyl_bgra(self, d: int) -> np.ndarray:
        s = 2
        D = d * s
        yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
        cx = (D - 1) * 0.5
        dx, dy = (xx - cx) / (D * 0.5), (yy - cx) / (D * 0.5)
        r = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        out = np.zeros((D, D, 4), dtype=np.float32)
        grooves = np.sin(r * 135.0) * 5.0
        sheen = 28.0 * (np.cos(2.0 * (ang - 0.65)) ** 6) * np.clip((r - 0.34) / 0.15, 0, 1) * (r <= 0.96)
        base = 22.0 + grooves + sheen
        out[:, :, 0] = np.clip(base + 3.0, 0, 255)
        out[:, :, 1] = np.clip(base, 0, 255)
        out[:, :, 2] = np.clip(base, 0, 255)
        out[:, :, 3] = np.clip((0.99 - r) / 0.03, 0.0, 1.0) * 255.0
        out[r < 0.045, 3] = 0.0
        return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (d, d), interpolation=cv2.INTER_AREA)

    def _fit_title_layout(self, draw: ImageDraw.ImageDraw, title: str, max_w: int) -> Tuple[List[str], ImageFont.ImageFont, int]:
        """Try 76px->62px single-line bold, then cleanly wrap across 2 balanced lines (54->46->42px) before ever truncating!"""
        for sz in (76, 68, 60):
            f = self._load_font_size("bold", sz)
            if draw.textlength(title, font=f) <= max_w:
                return [title], f, int(round(sz * 1.06 * self.sy))

        words = title.split()
        if len(words) >= 2:
            for sz2 in (54, 48, 44):
                f2 = self._load_font_size("bold", sz2)
                best_split = None
                best_diff = 1e9
                for k in range(1, len(words)):
                    l1 = " ".join(words[:k])
                    l2 = " ".join(words[k:])
                    w1, w2 = draw.textlength(l1, font=f2), draw.textlength(l2, font=f2)
                    if w1 <= max_w and w2 <= max_w and abs(w1 - w2) < best_diff:
                        best_diff = abs(w1 - w2)
                        best_split = [l1, l2]
                if best_split is not None:
                    return best_split, f2, int(round(sz2 * 1.12 * self.sy))

        f_min = self._load_font_size("bold", 44)
        t = title
        while len(t) > 1 and draw.textlength(t + "...", font=f_min) > max_w:
            t = t[:-1]
        return [t.rstrip() + "..."], f_min, int(round(50 * self.sy))

    def _fit_artist_layout(self, draw: ImageDraw.ImageDraw, artist: str, max_w: int) -> Tuple[str, ImageFont.ImageFont]:
        for sz in (44, 39, 34):
            f = self._load_font_size("regular", sz)
            if draw.textlength(artist, font=f) <= max_w:
                return artist, f
        f_min = self._load_font_size("regular", 32)
        t = artist
        while len(t) > 1 and draw.textlength(t + "...", font=f_min) > max_w:
            t = t[:-1]
        return t.rstrip() + "...", f_min

    def _get_static_card_bgra(
        self,
        song_name: str,
        artist_name: str,
        album_art_bgr: np.ndarray,
        track_idx: int,
        track_count: int,
        palette: Dict[str, np.ndarray],
        is_crossfading: bool,
    ) -> np.ndarray:
        key = (track_idx, song_name, artist_name) if not is_crossfading else None
        if key is not None and key == self._static_cache_key and self._static_card_bgra is not None:
            return self._static_card_bgra

        card_pil = Image.new("RGBA", (self.card_w, self.card_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(card_pil)

        p_rgb = tuple(int(c) for c in palette["primary"][::-1])
        h_rgb = tuple(int(c) for c in palette["highlight"][::-1])

        # Soft modern visionOS-style top-lit specular glass edge (no heavy dark box border!)
        draw.rounded_rectangle([1, 1, self.card_w - 2, self.card_h - 2], radius=self.rad, outline=(255, 255, 255, 58), width=1)
        draw.line([(self.rad, 1), (self.card_w - self.rad, 1)], fill=h_rgb + (135,), width=max(1, int(round(1.5 * self.sc))))

        # Soft Gaussian-blurred shadow behind HUGE 340x340 Album Artwork
        sh_pil = Image.fromarray(cv2.cvtColor(self.art_shadow_bgra, cv2.COLOR_BGRA2RGBA), mode="RGBA")
        card_pil.alpha_composite(sh_pil, (self.art_x - self.art_sh_pad, self.art_y - self.art_sh_pad))

        art_resized = cv2.resize(album_art_bgr, (self.art_sz, self.art_sz), interpolation=cv2.INTER_AREA)
        art_pil = Image.fromarray(cv2.cvtColor(art_resized, cv2.COLOR_BGR2RGB)).convert("RGBA")
        art_pil.putalpha(self.art_mask)
        card_pil.alpha_composite(art_pil, (self.art_x, self.art_y))
        draw.rounded_rectangle(
            [self.art_x, self.art_y, self.art_x + self.art_sz - 1, self.art_y + self.art_sz - 1],
            radius=self.art_rad, outline=(255, 255, 255, 78), width=1,
        )

        # Clean Editorial Top Track Label
        cur_y = self.art_y + int(round(8 * self.sy))
        if self.cfg.show_track_counter:
            dot_r = max(3, int(round(4.5 * self.sc)))
            dot_x, dot_y = self.tx + dot_r, cur_y + int(round(9 * self.sy))
            draw.ellipse([dot_x - dot_r - 2, dot_y - dot_r - 2, dot_x + dot_r + 2, dot_y + dot_r + 2], fill=p_rgb + (100,))
            draw.ellipse([dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r], fill=h_rgb + (255,))
            badge_txt = f"TRACK {track_idx + 1:02d} / {track_count:02d}"
            _draw_text_top_aligned(draw, (self.tx + dot_r * 2 + int(round(12 * self.sx)), cur_y), badge_txt, self.font_badge, (240, 236, 230, 218))

        # BIG BOLD SONG TITLE (76px!) + BIG ARTIST NAME (44px!)
        title_lines, title_font, line_step = self._fit_title_layout(draw, song_name, self.tw)
        title_y = cur_y + int(round(42 * self.sy))
        for li, line_txt in enumerate(title_lines):
            ly = title_y + li * line_step
            _draw_text_top_aligned(draw, (self.tx + 2, ly + 3), line_txt, title_font, (0, 0, 0, 105), anchor_offset_ref="Hg")
            _draw_text_top_aligned(draw, (self.tx, ly), line_txt, title_font, (255, 255, 255, 254), anchor_offset_ref="Hg")

        title_bottom = title_y + len(title_lines) * line_step
        artist_y = title_bottom + int(round(18 * self.sy if len(title_lines) == 1 else 10 * self.sy))

        by_font = self._load_font_size("regular", 35)
        by_w = draw.textlength("by ", font=by_font)
        fit_artist, artist_font = self._fit_artist_layout(draw, artist_name, self.tw - by_w)
        _draw_text_top_aligned(draw, (self.tx, artist_y + int(round(7 * self.sy))), "by ", by_font, (232, 226, 218, 185), anchor_offset_ref="Hg")
        _draw_text_top_aligned(draw, (self.tx + by_w + 1, artist_y + 2), fit_artist, artist_font, (0, 0, 0, 80), anchor_offset_ref="Hg")
        _draw_text_top_aligned(draw, (self.tx + by_w, artist_y), fit_artist, artist_font, (252, 248, 242, 248), anchor_offset_ref="Hg")

        # Anti-aliased Progress Scrubber Background Track
        draw.rounded_rectangle([self.tx, self.prog_y, self.tx + self.tw, self.prog_y + self.prog_h], radius=self.prog_h // 2, fill=(255, 255, 255, 42))

        bgra = cv2.cvtColor(np.array(card_pil), cv2.COLOR_RGBA2BGRA)
        if key is not None:
            self._static_cache_key = key
            self._static_card_bgra = bgra
        return bgra

    def render(
        self,
        frame_bgr: np.ndarray,
        song_name: str,
        artist_name: str,
        album_art_bgr: np.ndarray,
        t: float,
        local_t: float,
        song_dur: float,
        mixtape_t: float,
        mixtape_dur: float,
        track_idx: int,
        track_count: int,
        eq_vals: np.ndarray,
        peak_vals: np.ndarray,
        palette: Dict[str, np.ndarray],
        is_crossfading: bool = False,
    ) -> None:
        cx = self.w // 2
        x0 = cx - self.card_w // 2
        y1 = int(round(892 * self.sy))
        y0 = y1 - self.card_h
        x1 = x0 + self.card_w

        # 1. Soft feathered drop shadow behind card
        bx0, by0 = max(0, x0 - self.pad), max(0, y0 - self.pad)
        bx1, by1 = min(self.w, x1 + self.pad), min(self.h, y1 + self.pad)
        sx0, sy0 = bx0 - (x0 - self.pad), by0 - (y0 - self.pad)
        sx1, sy1 = sx0 + (bx1 - bx0), sy0 + (by1 - by0)
        frame_bgr[by0:by1, bx0:bx1] = ((frame_bgr[by0:by1, bx0:bx1].astype(np.uint16) * self.sh_inv_u16[sy0:sy1, sx0:sx1]) >> 8).astype(np.uint8)

        # 2. Creamy Spatial Frosted Glass with Ambient Artwork Palette Wash
        roi = frame_bgr[y0:y1, x0:x1]
        small = cv2.resize(roi, (max(16, self.card_w // 6), max(16, self.card_h // 6)), interpolation=cv2.INTER_AREA)
        blur_small = cv2.GaussianBlur(small, (0, 0), sigmaX=7.5, sigmaY=7.5)
        blurred_roi = cv2.resize(blur_small, (self.card_w, self.card_h), interpolation=cv2.INTER_LINEAR)

        deep_velvet = np.array([22.0, 20.0, 26.0], dtype=np.float32) * 0.72 + palette["ambient"] * 0.28
        wash = (
            deep_velvet[None, None, :] * 0.42
            + self.wash_p * palette["primary"][None, None, :]
            + self.wash_s * palette["secondary"][None, None, :]
        )
        tint_u8 = np.clip(wash, 0, 255).astype(np.uint8)
        frosted_u8 = cv2.addWeighted(blurred_roi, 0.58, tint_u8, 1.0, 0.0)
        comp = (frosted_u8.astype(np.uint16) * self.mask_u16 + roi.astype(np.uint16) * (255 - self.mask_u16) + 127) // 255
        frame_bgr[y0:y1, x0:x1] = comp.astype(np.uint8)

        if self.cfg.show_vinyl_peek and self.vinyl_base_bgra is not None:
            vc = self.vinyl_sz * 0.5
            M = cv2.getRotationMatrix2D((vc, vc), -t * 32.0, 1.0)
            vinyl_rot = cv2.warpAffine(self.vinyl_base_bgra, M, (self.vinyl_sz, self.vinyl_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            lr = max(4, int(round(self.vinyl_sz * 0.17)))
            p_bgr = tuple(int(c) for c in palette["primary"])
            h_bgr = tuple(int(c) for c in palette["highlight"])
            cv2.circle(vinyl_rot, (int(vc), int(vc)), lr, p_bgr + (245,), -1, cv2.LINE_AA)
            cv2.circle(vinyl_rot, (int(vc), int(vc)), lr, h_bgr + (225,), max(1, int(round(1.5 * self.sc))), cv2.LINE_AA)
            cv2.circle(vinyl_rot, (int(vc), int(vc)), max(2, int(round(4 * self.sc))), (22, 22, 26, 255), -1, cv2.LINE_AA)
            vx = x0 + self.art_x + int(round(82 * self.sx))
            vy = y0 + self.art_y + (self.art_sz - self.vinyl_sz) // 2
            _alpha_composite_roi(frame_bgr, vinyl_rot, vx, vy)

        # 3. Cached Static Card UI
        static_bgra = self._get_static_card_bgra(song_name, artist_name, album_art_bgr, track_idx, track_count, palette, is_crossfading)
        _alpha_composite_roi(frame_bgr, static_bgra, x0, y0)

        # 4. Smooth Rounded Gradient Progress Fill + Glow Playhead + Uniform Glyph Atlas Timers
        prog_frac = max(0.0, min(1.0, local_t / max(0.001, song_dur)))
        fill_w = max(self.prog_h, int(round(self.tw * prog_frac)))
        px_s = x0 + self.tx
        py_s = y0 + self.prog_y
        if fill_w > 0:
            u = np.linspace(0.0, 1.0, fill_w, dtype=np.float32)[None, :, None]
            col_arr = palette["primary"][None, None, :] * (1.0 - u) + palette["secondary"][None, None, :] * u
            fill_bgra = np.zeros((self.prog_h, fill_w, 4), dtype=np.uint8)
            fill_bgra[:, :, :3] = np.clip(col_arr, 0, 255).astype(np.uint8)
            pm = Image.new("L", (fill_w * 2, self.prog_h * 2), 0)
            ImageDraw.Draw(pm).rounded_rectangle([0, 0, fill_w * 2 - 1, self.prog_h * 2 - 1], radius=self.prog_h, fill=255)
            fill_bgra[:, :, 3] = np.array(pm.resize((fill_w, self.prog_h), Image.Resampling.LANCZOS), dtype=np.uint8)
            _alpha_composite_roi(frame_bgr, fill_bgra, px_s, py_s)

            tip_x = px_s + fill_w - self.prog_h // 2
            tip_y = py_s + self.prog_h // 2
            cv2.circle(frame_bgr, (tip_x, tip_y), max(6, int(round(8.5 * self.sc))), (255, 255, 255), -1, cv2.LINE_AA)

        # Both left & right timers via exact same Glyph Atlas for identical crisp alignment!
        self.atlas_time.draw_text(frame_bgr, _format_mmss(local_t), x0 + self.tx, y0 + self.time_y, right_align=False)
        self.atlas_time_dim.draw_text(frame_bgr, _format_mmss(song_dur), x0 + self.tx + self.tw, y0 + self.time_y, right_align=True)
        if self.cfg.show_mixtape_progress:
            mix_str = f"MIXTAPE  {_format_mmss(mixtape_t)} / {_format_mmss(mixtape_dur)}"
            self.atlas_mix.draw_text(frame_bgr, mix_str, x0 + self.tx + self.tw, y0 + self.art_y + int(round(8 * self.sy)), right_align=True)

        # 5. BIG BLENDED SMOOTH CAPSULE EQ BARS FLUSH ON TOP BEVEL OF SHOWCASE!
        eq_x0 = cx - self.eq_w // 2
        eq_y0 = y0 - self.eq_base_y + 1
        self._draw_fast_blended_eq(frame_bgr, eq_x0, eq_y0, self.eq_w, self.eq_h, self.eq_base_y, eq_vals, peak_vals, palette)

    def _draw_fast_blended_eq(
        self,
        frame_bgr: np.ndarray,
        x0: int,
        y0: int,
        w: int,
        h: int,
        base_y: int,
        eq_vals: np.ndarray,
        peak_vals: np.ndarray,
        palette: Dict[str, np.ndarray],
    ) -> None:
        n_bars = len(eq_vals)
        eq_bgra = np.zeros((h, w, 4), dtype=np.uint8)
        max_up = int(round(base_y * 0.92))
        max_ref = max(6, h - base_y - 6)

        p_bgr = palette["primary"]
        s_bgr = palette["secondary"]
        h_bgr = palette["highlight"]
        bar_w = self.bar_w
        cap_h = self.cap_h

        for i in range(n_bars):
            u = i / max(1, n_bars - 1)
            val = float(np.clip(eq_vals[i], 0.06, 1.0))
            pk = float(np.clip(peak_vals[i], 0.06, 1.0))
            edge_fade = self.edge_fades[i]
            alpha_base = int(round((215 + 40 * val) * edge_fade))

            base_col = p_bgr * (1.0 - u) + s_bgr * u
            bx = self.bar_xs[i]
            bx_end = min(w, bx + bar_w)
            cur_bw = bx_end - bx
            if cur_bw <= 0:
                continue

            bar_h = max(bar_w + 2, int(round(val * max_up)))
            by_top = max(2, base_y - bar_h)

            v_ramp = np.linspace(0.54 * val, 0.0, base_y - by_top, dtype=np.float32)[:, None, None]
            bar_cols = base_col[None, None, :] * (1.0 - v_ramp) + h_bgr[None, None, :] * v_ramp
            eq_bgra[by_top:base_y, bx:bx_end, :3] = np.clip(bar_cols, 0, 255).astype(np.uint8)
            eq_bgra[by_top:base_y, bx:bx_end, 3] = alpha_base

            if by_top + cap_h <= base_y:
                eq_bgra[by_top : by_top + cap_h, bx:bx_end, 3] = (self.cap_alpha[:, :cur_bw] * alpha_base).astype(np.uint8)

            pk_y = max(1, base_y - max(bar_w + 4, int(round(pk * max_up))) - max(4, int(round(5 * self.sy))))
            pk_h = max(2, int(round(2.5 * self.sy)))
            eq_bgra[pk_y : pk_y + pk_h, bx:bx_end, :3] = np.clip(base_col * 0.55 + h_bgr * 0.45, 0, 255).astype(np.uint8)
            eq_bgra[pk_y : pk_y + pk_h, bx:bx_end, 3] = int(round(225 * edge_fade))

            ref_h = max(2, int(round(val * max_ref)))
            ry_end = min(h, base_y + 2 + ref_h)
            if ry_end > base_y + 2:
                r_fade = np.linspace(92.0 * edge_fade * val, 0.0, ry_end - (base_y + 2), dtype=np.float32)
                eq_bgra[base_y + 2 : ry_end, bx:bx_end, :3] = np.clip(base_col, 0, 255).astype(np.uint8)
                eq_bgra[base_y + 2 : ry_end, bx:bx_end, 3] = np.clip(r_fade[:, None], 0, 255).astype(np.uint8)

        # Downsampled blur with transparent margin padding so glow fades smoothly to ZERO (no box seam!)
        pad_x = max(18, int(round(32 * self.sx)))
        pad_y = max(12, int(round(24 * self.sy)))
        px0 = max(0, x0 - pad_x)
        py0 = max(0, y0 - pad_y)
        px1 = min(self.w, x0 + w + pad_x)
        py1 = min(self.h, y0 + h + pad_y)
        pw, ph = px1 - px0, py1 - py0
        ox, oy = x0 - px0, y0 - py0

        eq_pad = np.zeros((ph, pw, 4), dtype=np.uint8)
        eq_pad[oy : oy + h, ox : ox + w] = eq_bgra

        small = cv2.resize(eq_pad, (max(8, pw // 3), max(8, ph // 3)), interpolation=cv2.INTER_AREA)
        glow_sm = cv2.GaussianBlur(small, (0, 0), sigmaX=max(2.5, 5.2 * self.sc), sigmaY=max(2.5, 5.2 * self.sc))
        glow_full = cv2.resize(glow_sm, (pw, ph), interpolation=cv2.INTER_LINEAR)

        roi = frame_bgr[py0:py1, px0:px1]
        base_pad = oy + base_y
        sh_a = (glow_full[:base_pad, :, 3:4].astype(np.float32) * (0.22 / 255.0))
        blended_bg = roi.copy()
        blended_bg[:base_pad, :, :] = np.clip(roi[:base_pad, :, :].astype(np.float32) * (1.0 - sh_a), 0, 255).astype(np.uint8)

        glow_add = cv2.convertScaleAbs((glow_full[:, :, :3].astype(np.float32) * (glow_full[:, :, 3:4].astype(np.float32) * (0.55 / 255.0))))
        blended = cv2.add(blended_bg, glow_add)

        fg_a = eq_pad[:, :, 3:4].astype(np.uint16)
        out = (eq_pad[:, :, :3].astype(np.uint16) * fg_a + blended.astype(np.uint16) * (255 - fg_a) + 127) // 255
        frame_bgr[py0:py1, px0:px1] = out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Main MixtapeVisualizer Pipeline
# ---------------------------------------------------------------------------

class _PreparedTrack:
    def __init__(
        self,
        spec: TrackSpec,
        start_t: float,
        end_t: float,
        bg_bgr: np.ndarray,
        art_bgr: np.ndarray,
        palette: Dict[str, np.ndarray],
    ):
        self.spec = spec
        self.start_t = start_t
        self.end_t = end_t
        self.duration = end_t - start_t
        self.bg_bgr = bg_bgr
        self.art_bgr = art_bgr
        self.palette = palette


class MixtapeVisualizer:
    def __init__(
        self,
        tracks: Sequence[TrackSpec],
        audio_path: Optional[str] = None,
        config: Optional[VisualizerConfig] = None,
    ):
        if not tracks:
            raise ValueError("At least one TrackSpec is required.")
        self.cfg = config or VisualizerConfig()
        self.audio_path = audio_path
        self.w = self.cfg.width
        self.h = self.cfg.height

        self.tracks: List[_PreparedTrack] = []
        cursor = 0.0
        for tr in tracks:
            dur = tr.duration
            if dur is None and tr.audio_path:
                dur = get_audio_duration(tr.audio_path)
            if dur is None:
                dur = 180.0
            st = tr.start_time if tr.start_time is not None else cursor
            en = st + float(dur)
            cursor = max(cursor, en)

            raw_bg = _load_image_bgr(tr.background_image)
            kb_scale = 1.0 + self.cfg.ken_burns_amount * 1.4
            bg_bgr = _cover_resize(raw_bg, int(round(self.w * kb_scale)), int(round(self.h * kb_scale)))

            if tr.album_artwork is not None:
                raw_art = _load_image_bgr(tr.album_artwork)
            else:
                bh, bw = raw_bg.shape[:2]
                side = min(bh, bw)
                raw_art = raw_bg[(bh - side) // 2 : (bh + side) // 2, (bw - side) // 2 : (bw + side) // 2]
            art_bgr = _cover_resize(raw_art, 512, 512)

            palette = extract_image_palette(bg_bgr, art_bgr)
            self.tracks.append(_PreparedTrack(tr, st, en, bg_bgr, art_bgr, palette))

        self.total_duration = self.tracks[-1].end_t
        self.audio_timeline = self._build_audio_timeline(audio_path)

        self.studio_layer = StudioRoomLayer(self.w, self.h) if self.cfg.studio_room_enabled else None
        emitters = self.studio_layer.note_emitters if self.studio_layer else [
            (int(self.w * 0.2), int(self.h * 0.65), -0.15),
            (int(self.w * 0.8), int(self.h * 0.65), 0.15),
        ]
        self.particles = StudioParticles(
            self.w, self.h, emitters,
            mote_count=self.cfg.mote_count,
            note_rate=self.cfg.note_emission_rate,
            seed=self.cfg.seed,
        )
        self.dock_renderer = MusicDockRenderer(self.w, self.h, self.cfg)

    def _build_audio_timeline(self, audio_path: Optional[str]) -> AudioFeatureTimeline:
        if audio_path and os.path.exists(audio_path):
            samples, sr = _read_audio_mono(audio_path)
            return AudioFeatureTimeline.from_audio_samples(samples, sr, self.cfg.fps, self.cfg.num_eq_bars, self.total_duration)

        if any(tr.spec.audio_path for tr in self.tracks):
            sr = 44100
            total_samples = int(math.ceil(self.total_duration * sr))
            mix = np.zeros(total_samples, dtype=np.float32)
            for tr in self.tracks:
                if tr.spec.audio_path and os.path.exists(tr.spec.audio_path):
                    s, s_sr = _read_audio_mono(tr.spec.audio_path, target_sr=sr)
                    if s_sr != sr:
                        new_len = int(round(len(s) * sr / float(s_sr)))
                        s = np.interp(np.linspace(0, len(s) - 1, new_len), np.arange(len(s)), s).astype(np.float32)
                    i0 = int(round(tr.start_t * sr))
                    take = min(len(s), total_samples - i0)
                    if take > 0:
                        mix[i0 : i0 + take] += s[:take]
            return AudioFeatureTimeline.from_audio_samples(mix, sr, self.cfg.fps, self.cfg.num_eq_bars, self.total_duration)

        return AudioFeatureTimeline.synthetic(self.total_duration, self.cfg.fps, self.cfg.num_eq_bars, seed=self.cfg.seed)

    def _sample_ken_burns_bg(self, track: _PreparedTrack, local_t: float, track_idx: int) -> np.ndarray:
        bg = track.bg_bgr
        bh, bw = bg.shape[:2]
        prog = local_t / max(1.0, track.duration)
        zoom = 1.0 + self.cfg.ken_burns_amount * (0.5 - 0.5 * math.cos(math.pi * prog))
        crop_w = min(bw, int(round(bw / zoom)))
        crop_h = min(bh, int(round(bh / zoom)))
        avail_x = max(0, bw - crop_w)
        avail_y = max(0, bh - crop_h)
        dir_x = 1.0 if track_idx % 2 == 0 else -1.0
        cx = int(round(avail_x * (0.5 + 0.38 * dir_x * math.sin(prog * math.pi - math.pi * 0.5))))
        cy = int(round(avail_y * (0.5 + 0.25 * math.cos(prog * math.pi))))
        crop = bg[cy : cy + crop_h, cx : cx + crop_w]
        return cv2.resize(crop, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def _apply_clear_translucent_veil(self, bg_bgr: np.ndarray, palette: Dict[str, np.ndarray]) -> np.ndarray:
        alpha = float(np.clip(self.cfg.veil_opacity, 0.0, 0.55))
        if alpha <= 0.001:
            return bg_bgr
        small = cv2.resize(bg_bgr, (max(32, self.w // 8), max(18, self.h // 8)), interpolation=cv2.INTER_AREA)
        blurred_small = cv2.GaussianBlur(small, (0, 0), sigmaX=7.0, sigmaY=7.0)
        ivory_mist = np.array([242.0, 246.0, 250.0], dtype=np.float32)
        pal_light = palette["highlight"] * 0.5 + ivory_mist * 0.5
        veil_small = blurred_small.astype(np.float32) * 0.58 + pal_light[None, None, :] * 0.42
        veil_layer = cv2.resize(np.clip(veil_small, 0, 255).astype(np.uint8), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(bg_bgr, 1.0 - alpha, veil_layer, alpha, 0.0)

    def _get_track_state(self, t: float) -> Tuple[int, int, float]:
        t = max(0.0, min(self.total_duration, t))
        idx = 0
        for i, tr in enumerate(self.tracks):
            if t >= tr.start_t:
                idx = i
        tr = self.tracks[idx]
        cf = self.cfg.crossfade_duration

        if idx + 1 < len(self.tracks) and cf > 0.0:
            next_tr = self.tracks[idx + 1]
            half_cf = cf * 0.5
            if t >= next_tr.start_t - half_cf:
                return idx, idx + 1, _smoothstep(next_tr.start_t - half_cf, next_tr.start_t + half_cf, t)
        if idx > 0 and cf > 0.0:
            half_cf = cf * 0.5
            if t < tr.start_t + half_cf:
                return idx - 1, idx, _smoothstep(tr.start_t - half_cf, tr.start_t + half_cf, t)
        return idx, idx, 0.0

    def render_frame(self, t: float) -> np.ndarray:
        t = float(max(0.0, min(self.total_duration, t)))
        i0, i1, blend = self._get_track_state(t)
        tr0 = self.tracks[i0]
        tr1 = self.tracks[i1]

        eq_vals, peak_vals, bass, mid, high, onset = self.audio_timeline.sample(t)
        energy = float(np.clip(0.45 * bass + 0.35 * mid + 0.20 * high, 0.0, 1.0))

        # Layer 1: Cross-dissolved Panoramic Background Image
        bg0 = self._sample_ken_burns_bg(tr0, max(0.0, t - tr0.start_t), i0)
        is_cf = i1 != i0 and blend > 0.001
        if is_cf:
            bg1 = self._sample_ken_burns_bg(tr1, max(0.0, t - tr1.start_t), i1)
            bg = cv2.addWeighted(bg0, 1.0 - blend, bg1, blend, 0.0)
            palette = blend_palettes(tr0.palette, tr1.palette, blend)
        else:
            bg = bg0
            palette = tr0.palette

        # Layer 2: Bright, Clear ~20% Translucent Atmospheric Veil
        frame = self._apply_clear_translucent_veil(bg, palette)

        disp_idx = i1 if blend >= 0.5 else i0
        disp_tr = self.tracks[disp_idx]
        local_t = max(0.0, min(disp_tr.duration, t - disp_tr.start_t))
        song_prog = local_t / max(1.0, disp_tr.duration)

        # Layer 3: Cozy Architectural Analog Studio Room + Rising Notes & Motes
        if self.studio_layer is not None:
            self.studio_layer.composite(frame, t, bass, mid, high, palette=palette)
        self.particles.draw(frame, t, song_prog, energy, palette)

        # Layer 4: Spatial Frosted Glass Music Showcase + HUGE 340px Artwork + BIG Fonts + Blended EQ
        art_blended = cv2.addWeighted(tr0.art_bgr, 1.0 - blend, tr1.art_bgr, blend, 0.0) if is_cf else disp_tr.art_bgr
        self.dock_renderer.render(
            frame_bgr=frame,
            song_name=disp_tr.spec.song_name,
            artist_name=disp_tr.spec.artist_name,
            album_art_bgr=art_blended,
            t=t,
            local_t=local_t,
            song_dur=disp_tr.duration,
            mixtape_t=t,
            mixtape_dur=self.total_duration,
            track_idx=disp_idx,
            track_count=len(self.tracks),
            eq_vals=eq_vals,
            peak_vals=peak_vals,
            palette=palette,
            is_crossfading=is_cf,
        )

        return frame

    def save_frame_png(self, t: float, out_path: str) -> np.ndarray:
        frame = self.render_frame(t)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, frame)
        return frame

    def render_storyboard(
        self,
        timestamps: Sequence[float],
        out_path: str,
        cols: int = 2,
        thumb_width: int = 960,
        labels: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        thumbs = []
        thumb_h = int(round(thumb_width * (self.h / float(self.w))))
        for idx, ts in enumerate(timestamps):
            fr = self.render_frame(ts)
            th = cv2.resize(fr, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA)
            lbl = labels[idx] if (labels and idx < len(labels)) else f"t = {_format_mmss(ts)} ({ts:.1f}s)"
            cv2.rectangle(th, (12, 12), (min(thumb_width - 12, 16 + len(lbl) * 11), 44), (18, 20, 26), -1)
            cv2.putText(th, lbl, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 240, 200), 1, cv2.LINE_AA)
            thumbs.append(th)

        rows = int(math.ceil(len(thumbs) / float(cols)))
        pad = 16
        grid_w = cols * thumb_width + (cols + 1) * pad
        grid_h = rows * thumb_h + (rows + 1) * pad
        board = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)

        for idx, th in enumerate(thumbs):
            r = idx // cols
            c = idx % cols
            x = pad + c * (thumb_width + pad)
            y = pad + r * (thumb_h + pad)
            board[y : y + thumb_h, x : x + thumb_width] = th

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, board)
        return board

    def render_video(
        self,
        out_path: str,
        max_duration: Optional[float] = None,
        crf: int = 18,
        preset: str = "medium",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        dur = min(self.total_duration, max_duration) if max_duration else self.total_duration
        n_frames = max(1, int(round(dur * self.cfg.fps)))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}",
            "-r", str(self.cfg.fps), "-i", "pipe:0",
        ]
        if self.audio_path and os.path.exists(self.audio_path):
            cmd += ["-i", self.audio_path, "-t", f"{dur:.3f}", "-c:a", "aac", "-b:a", "256k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", out_path]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for i in range(n_frames):
                frame = self.render_frame(i / float(self.cfg.fps))
                proc.stdin.write(frame.tobytes())
                if progress_callback and (i % self.cfg.fps == 0 or i == n_frames - 1):
                    progress_callback(i + 1, n_frames)
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                err = proc.stderr.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg failed ({ret}): {err}")
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        return out_path

