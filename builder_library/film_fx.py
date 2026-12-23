"""
Final post-processing finishing layer:
- Color Grading presets: "default", "bw"/"noir", "vintage_70s"/"warm", "vhs", "sepia", "cool_doc"
- Procedural Vintage Film Crackling: cached dust flecks, hairline scratches & gate flicker
- 35mm Emulsion Grain & Vignette pass
"""

import cv2
import numpy as np

from .visual_core import apply_vignette

_GRAIN_CACHE = []
_GRAIN_U8_CACHE = {}
_CRACKLE_CACHE = {}
_LUT_CACHE = {}


def init_film_grain_cache(w=960, h=540, count=12):
    if _GRAIN_CACHE:
        return
    rng = np.random.default_rng(42)
    for _ in range(count):
        _GRAIN_CACHE.append(rng.normal(0.0, 9.5, (h, w)).astype(np.float32))
    _GRAIN_U8_CACHE.clear()


def _get_scaled_grain_u8(w, h, idx, intensity):
    key = (w, h, idx, round(float(intensity), 4))
    cached = _GRAIN_U8_CACHE.get(key)
    if cached is not None:
        return cached
    g_tex = _GRAIN_CACHE[idx]
    grain = cv2.resize(g_tex, (w, h), interpolation=cv2.INTER_LINEAR) if (g_tex.shape[1] != w or g_tex.shape[0] != h) else g_tex
    scaled = np.rint(grain * intensity)
    pos = np.clip(scaled, 0, 255).astype(np.uint8)
    neg = np.clip(-scaled, 0, 255).astype(np.uint8)
    res = (cv2.merge([pos, pos, pos]), cv2.merge([neg, neg, neg]))
    _GRAIN_U8_CACHE[key] = res
    return res


def _get_crackle_bank(w, h, count=24):
    """Generates cached dust, micro-fleck, and vertical scratch masks at half-res."""
    key = (w, h)
    if key in _CRACKLE_CACHE:
        return _CRACKLE_CACHE[key]

    sw, sh = max(160, w // 2), max(90, h // 2)
    rng = np.random.default_rng(1977)
    bank = []
    for _ in range(count):
        bright_mask = np.zeros((sh, sw), dtype=np.uint8)
        dark_mask = np.zeros((sh, sw), dtype=np.uint8)

        # Tiny organic emulsion dust specks
        for _ in range(int(rng.integers(14, 34))):
            cx, cy = int(rng.integers(0, sw)), int(rng.integers(0, sh))
            r = int(rng.integers(1, 3))
            val = int(rng.integers(45, 115))
            target = bright_mask if rng.random() > 0.45 else dark_mask
            cv2.circle(target, (cx, cy), r, val, -1)

        # Occasional thin vertical celluloid hair scratch
        if rng.random() < 0.42:
            sx = int(rng.integers(int(sw * 0.08), int(sw * 0.92)))
            y1 = int(rng.integers(0, sh // 2))
            y2 = min(sh - 1, y1 + int(rng.integers(sh // 4, sh)))
            cv2.line(bright_mask if rng.random() > 0.35 else dark_mask, (sx, y1), (sx + int(rng.integers(-2, 3)), y2), int(rng.integers(38, 90)), 1)

        b_full = cv2.resize(bright_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        d_full = cv2.resize(dark_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        bank.append((cv2.merge([b_full, b_full, b_full]), cv2.merge([d_full, d_full, d_full])))

    _CRACKLE_CACHE[key] = bank
    return bank


def _get_curve_lut(name):
    if name in _LUT_CACHE:
        return _LUT_CACHE[name]
    x = np.arange(256, dtype=np.float32) / 255.0
    if name == "noir":
        y = np.clip((x - 0.5) * 1.24 + 0.5, 0.0, 1.0)
        lut = (y * 255.0).astype(np.uint8)
    elif name == "vintage_70s":
        # Lifted faded shadow floor + gentle warm S-curve
        b = np.clip(14 + (x ** 1.08) * 218, 0, 255).astype(np.uint8)
        g = np.clip(10 + (x ** 0.98) * 238, 0, 255).astype(np.uint8)
        r = np.clip(12 + (x ** 0.92) * 244, 0, 255).astype(np.uint8)
        lut = np.dstack([b, g, r])
    else:
        lut = np.arange(256, dtype=np.uint8)
    _LUT_CACHE[name] = lut
    return lut


def apply_color_grade(frame, grade="default", frame_idx=0):
    g = str(grade or "default").strip().lower()
    if g in ("default", "none", "clean"):
        return frame

    if g in ("bw", "noir", "monochrome"):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if g == "noir":
            gray = cv2.LUT(gray, _get_curve_lut("noir"))
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if g in ("sepia", "aged"):
        sepia_m = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393],
        ], dtype=np.float32)
        return np.clip(cv2.transform(frame, sepia_m), 0, 255).astype(np.uint8)

    if g in ("vintage_70s", "warm", "warm_kodak"):
        return cv2.LUT(frame, _get_curve_lut("vintage_70s"))

    if g in ("cool_doc", "modern", "slate"):
        out = frame.astype(np.float32)
        out[:, :, 0] = np.clip(out[:, :, 0] * 1.06 + 4.0, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] * 0.94, 0, 255)
        return out.astype(np.uint8)

    if g == "vhs":
        b, ch_g, r = cv2.split(frame)
        shift = 2 + (frame_idx % 3 == 0)
        out = cv2.merge([np.roll(b, -shift, axis=1), ch_g, np.roll(r, shift, axis=1)])
        # Subtle CRT scanlines every 4 rows
        out[::4, :, :] = (out[::4, :, :].astype(np.float32) * 0.84).astype(np.uint8)
        return out

    return frame


def apply_vintage_crackle(frame, frame_idx, crackle=0.25):
    strength = float(np.clip(crackle, 0.0, 1.0))
    if strength <= 0.01:
        return frame
    h, w = frame.shape[:2]
    bank = _get_crackle_bank(w, h)
    b_mask, d_mask = bank[(frame_idx // 2) % len(bank)]

    if strength < 0.98:
        b_scaled = cv2.convertScaleAbs(b_mask, alpha=strength)
        d_scaled = cv2.convertScaleAbs(d_mask, alpha=strength)
    else:
        b_scaled, d_scaled = b_mask, d_mask

    out = cv2.subtract(cv2.add(frame, b_scaled), d_scaled)
    # Subtle projector gate brightness flicker
    if frame_idx % 3 == 0:
        flicker = 1.0 + (((frame_idx * 7) % 5) - 2) * 0.008 * strength
        out = cv2.convertScaleAbs(out, alpha=flicker, beta=0)
    return out


def apply_analog_film_emulation(frame, frame_idx, intensity=0.032):
    h, w = frame.shape[:2]
    if not _GRAIN_CACHE:
        init_film_grain_cache(min(960, max(64, w // 2)), min(540, max(64, h // 2)))

    if frame_idx % 24 == 0:
        dx, dy = (frame_idx % 3 - 1) * 0.3, (frame_idx % 2) * 0.3
        if dx != 0.0 or dy != 0.0:
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            frame = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    pos, neg = _get_scaled_grain_u8(w, h, frame_idx % len(_GRAIN_CACHE), intensity)
    return cv2.subtract(cv2.add(frame, pos), neg)


def apply_final_film_pass(frame, frame_idx, grade="default", crackle=0.25, grain_intensity=0.032, vignette=False):
    """Master finishing layer: color grade -> vintage crackling/scratches -> 35mm grain -> optional vignette."""
    out = apply_color_grade(frame, grade=grade, frame_idx=frame_idx)
    if crackle and float(crackle) > 0.01:
        out = apply_vintage_crackle(out, frame_idx, crackle=float(crackle))
    if grain_intensity and float(grain_intensity) > 0.001:
        out = apply_analog_film_emulation(out, frame_idx, intensity=float(grain_intensity))
    if vignette:
        apply_vignette(out)
    return out