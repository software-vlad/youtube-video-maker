#!/usr/bin/env python3
"""
mc_neo_ui.py - 2040 Premium Minecraft YouTube UI/UX & Sakuga VFX Suite
Pure Python + NumPy + OpenCV (with optional Pillow TrueType 2x supersampling)
Multiprocessing-safe (stateless analytic springs) & responsive (720p / 1080p / 9:16 Shorts).
"""

import os
import math
from collections import OrderedDict
import numpy as np
import cv2

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


class _LRU(OrderedDict):
    def __init__(self, cap=256):
        super().__init__()
        self.cap = cap

    def get_or_set(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = fn()
        self[key] = val
        if len(self) > self.cap:
            self.popitem(last=False)
        return val


_TEXT_CACHE = _LRU(512)
_VOXEL_CACHE = _LRU(256)
_PANEL_CACHE = _LRU(128)
_ICON_CACHE_SC = _LRU(256)
_FONT_CACHE = {}

# ==============================================================================
# 1. STATELESS HARMONIC SPRING PHYSICS & MOTION CURVES
# ==============================================================================
def clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / max(1e-6, e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def ease_out_expo(t):
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


def ease_out_back(t, s=1.70158):
    t = clamp01(t)
    u = t - 1.0
    return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)


def spring_eval(dt, stiffness=320.0, damping=18.0, mass=1.0):
    """Exact analytic 2nd-order harmonic spring from 0 -> 1. Deterministic at any dt."""
    if dt <= 0.0:
        return 0.0
    w0 = math.sqrt(stiffness / mass)
    zeta = damping / (2.0 * math.sqrt(stiffness * mass))
    if zeta < 0.999:
        wd = w0 * math.sqrt(1.0 - zeta * zeta)
        env = math.exp(-zeta * w0 * dt)
        return 1.0 - env * (math.cos(wd * dt) + (zeta / math.sqrt(1.0 - zeta * zeta)) * math.sin(wd * dt))
    if zeta <= 1.001:
        return 1.0 - math.exp(-w0 * dt) * (1.0 + w0 * dt)
    sq = math.sqrt(zeta * zeta - 1.0)
    r1, r2 = -w0 * (zeta - sq), -w0 * (zeta + sq)
    return 1.0 - ((r2 / (r2 - r1)) * math.exp(r1 * dt) - (r1 / (r2 - r1)) * math.exp(r2 * dt))


def window_spring(t, t_start, t_end, stiffness=340.0, damping=17.0, out_dur=0.25):
    if t < t_start or t > t_end:
        return False, 0.0, 0.0, 0.0
    ent = spring_eval(t - t_start, stiffness, damping)
    dt_out = t_end - t
    ex = smoothstep(0.0, out_dur, dt_out) if dt_out < out_dur else 1.0
    return True, ent, ex, ent * ex


def beat_pulse(t, bpm=128.0, sharpness=4.5):
    return math.exp(-((t * (bpm / 60.0)) % 1.0) * sharpness)


def cubic_bezier(p0, p1, p2, p3, u):
    u = clamp01(u)
    m = 1.0 - u
    return (
        (m ** 3) * p0[0] + 3 * (m ** 2) * u * p1[0] + 3 * m * (u ** 2) * p2[0] + (u ** 3) * p3[0],
        (m ** 3) * p0[1] + 3 * (m ** 2) * u * p1[1] + 3 * m * (u ** 2) * p2[1] + (u ** 3) * p3[1],
    )


def _ui_scale(W, H):
    return min(W, H) / 720.0


def _clamp_box(x, y, w, h, W, H, margin=12):
    return max(margin, min(W - w - margin, x)), max(margin, min(H - h - margin, y))


# ==============================================================================
# 2. TYPOGRAPHY ENGINE (2x Supersampled NeoFont + 3D Extruded VoxelFont)
# ==============================================================================
_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]


def _get_pil_font(px_size, font_path=None):
    key = (font_path or "auto", int(px_size))
    if key not in _FONT_CACHE:
        chosen = font_path if (font_path and os.path.exists(font_path)) else next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
        if chosen and _HAS_PIL:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(chosen, max(8, int(px_size)))
            except Exception:
                _FONT_CACHE[key] = None
        else:
            _FONT_CACHE[key] = None
    return _FONT_CACHE[key]


VOXEL_FONT_5X7 = {
    'A': ["01110","10001","10001","11111","10001","10001","10001"],
    'B': ["11110","10001","10001","11110","10001","10001","11110"],
    'C': ["01111","10000","10000","10000","10000","10000","01111"],
    'D': ["11110","10001","10001","10001","10001","10001","11110"],
    'E': ["11111","10000","10000","11110","10000","10000","11111"],
    'F': ["11111","10000","10000","11110","10000","10000","10000"],
    'G': ["01111","10000","10000","10111","10001","10001","01111"],
    'H': ["10001","10001","10001","11111","10001","10001","10001"],
    'I': ["11111","00100","00100","00100","00100","00100","11111"],
    'J': ["00111","00010","00010","00010","10010","10010","01100"],
    'K': ["10001","10010","10100","11000","10100","10010","10001"],
    'L': ["10000","10000","10000","10000","10000","10000","11111"],
    'M': ["10001","11011","10101","10101","10001","10001","10001"],
    'N': ["10001","11001","10101","10011","10001","10001","10001"],
    'O': ["01110","10001","10001","10001","10001","10001","01110"],
    'P': ["11110","10001","10001","11110","10000","10000","10000"],
    'Q': ["01110","10001","10001","10001","10101","10010","01101"],
    'R': ["11110","10001","10001","11110","10100","10010","10001"],
    'S': ["01111","10000","10000","01110","00001","00001","11110"],
    'T': ["11111","00100","00100","00100","00100","00100","00100"],
    'U': ["10001","10001","10001","10001","10001","10001","01110"],
    'V': ["10001","10001","10001","10001","10001","01010","00100"],
    'W': ["10001","10001","10001","10101","10101","11011","10001"],
    'X': ["10001","10001","01010","00100","01010","10001","10001"],
    'Y': ["10001","10001","01010","00100","00100","00100","00100"],
    'Z': ["11111","00001","00010","00100","01000","10000","11111"],
    '0': ["01110","10011","10101","10101","11001","10001","01110"],
    '1': ["00100","01100","00100","00100","00100","00100","01110"],
    '2': ["01110","10001","00001","00110","01000","10000","11111"],
    '3': ["11110","00001","00001","01110","00001","00001","11110"],
    '4': ["10001","10001","10001","11111","00001","00001","00001"],
    '5': ["11111","10000","10000","11110","00001","00001","11110"],
    '6': ["01111","10000","10000","11110","10001","10001","01110"],
    '7': ["11111","00001","00010","00100","01000","01000","01000"],
    '8': ["01110","10001","10001","01110","10001","10001","01110"],
    '9': ["01110","10001","10001","01111","00001","00001","11110"],
    '!': ["00100","00100","00100","00100","00100","00000","00100"],
    '?': ["01110","10001","00001","00110","00100","00000","00100"],
    '+': ["00000","00100","00100","11111","00100","00100","00000"],
    '-': ["00000","00000","00000","11111","00000","00000","00000"],
    '.': ["00000","00000","00000","00000","00000","01100","01100"],
    ',': ["00000","00000","00000","00000","00100","00100","01000"],
    ':': ["00000","01100","01100","00000","01100","01100","00000"],
    '/': ["00001","00010","00010","00100","01000","01000","10000"],
    '%': ["11001","11010","00010","00100","01000","01011","10011"],
    '*': ["00000","10101","01110","11111","01110","10101","00000"],
    '&': ["01100","10010","10100","01000","10101","10010","01101"],
    "'": ["00100","00100","01000","00000","00000","00000","00000"],
    '"': ["01010","01010","01010","00000","00000","00000","00000"],
    '(': ["00010","00100","01000","01000","01000","00100","00010"],
    ')': ["01000","00100","00010","00010","00010","00100","01000"],
    '[': ["01110","01000","01000","01000","01000","01000","01110"],
    ']': ["01110","00010","00010","00010","00010","00010","01110"],
    '#': ["01010","11111","01010","01010","11111","01010","00000"],
    ' ': ["000","000","000","000","000","000","000"],
}


def _voxel_text_mask(text):
    text = text.upper()
    cols = []
    for idx, ch in enumerate(text):
        g = VOXEL_FONT_5X7.get(ch, VOXEL_FONT_5X7[' '])
        cols.append(np.array([[1 if c == '1' else 0 for c in row] for row in g], dtype=np.uint8))
        if idx + 1 < len(text):
            cols.append(np.zeros((7, 1), dtype=np.uint8))
    return np.concatenate(cols, axis=1) if cols else np.zeros((7, 1), dtype=np.uint8)


def measure_voxel_text(text, px_size=4):
    m = _voxel_text_mask(text)
    ps = max(1, int(round(px_size)))
    return m.shape[1] * ps, m.shape[0] * ps


def _build_voxel_geom(text, ps, ex, ol, has_glow):
    bm = np.repeat(np.repeat(_voxel_text_mask(text), ps, axis=0), ps, axis=1)
    bh, bw = bm.shape
    pad = ol + ex + 4 + (8 if has_glow else 0)
    cw, ch = bw + pad * 2, bh + pad * 2
    cm = np.zeros((ch, cw), np.uint8)
    cm[pad:pad + bh, pad:pad + bw] = bm
    em = np.zeros((ch, cw), np.uint8)
    for step in range(1, ex + 1):
        em[pad + step:pad + step + bh, pad + step:pad + step + bw] |= bm
    comb = cm | em
    om = cv2.dilate(comb, np.ones((ol * 2 + 1, ol * 2 + 1), np.uint8)) if ol > 0 else comb
    gm = cv2.GaussianBlur((cm * 255).astype(np.uint8), (0, 0), max(2.0, ps * 0.85)).astype(np.float32) / 255.0 if has_glow else None
    yy = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    gx, gy = np.mgrid[0:ch, 0:cw].astype(np.float32)
    return bw, bh, cw, ch, pad, cm > 0, em > 0, om > 0, gm, yy, (gx * 0.55 + gy * 0.85) / max(1.0, float(cw + ch)), gx * 0.14 + gy * 0.18


def draw_voxel_text(img, text, pos, px_size=4, top_bgr=(255, 255, 255), bot_bgr=(190, 225, 255),
                    extrude_bgr=(35, 30, 48), outline_bgr=(14, 12, 18), extrude_px=None,
                    outline_px=None, align="center", alpha=1.0, sheen_phase=None,
                    enchanted=False, glow_bgr=None, glow_alpha=0.35):
    if alpha <= 0.01 or not text:
        return (0, 0)
    ps = max(1, int(round(px_size)))
    ex = max(1, ps // 2) if extrude_px is None else int(extrude_px)
    ol = max(1, (ps + 1) // 2) if outline_px is None else int(outline_px)
    bw, bh, cw, ch, pad, fm_all, em_all, om_all, glow_all, yy, diag, wave_base = _VOXEL_CACHE.get_or_set(
        (text.upper(), ps, ex, ol, glow_bgr is not None),
        lambda: _build_voxel_geom(text, ps, ex, ol, glow_bgr is not None)
    )
    cx, cy = int(pos[0]), int(pos[1])
    x0 = (cx - cw // 2) if align == "center" else ((cx - pad) if align == "left" else (cx - bw - pad))
    y0 = cy - ch // 2
    H, W = img.shape[:2]
    if x0 >= W or y0 >= H or x0 + cw <= 0 or y0 + ch <= 0:
        return (bw, bh)
    rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(W, x0 + cw), min(H, y0 + ch)
    sx0, sy0 = rx0 - x0, ry0 - y0
    sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)

    roi = img[ry0:ry1, rx0:rx1]
    om, em, fm = om_all[sy0:sy1, sx0:sx1], em_all[sy0:sy1, sx0:sx1], fm_all[sy0:sy1, sx0:sx1]

    if glow_all is not None and glow_alpha > 0.01:
        ga = glow_all[sy0:sy1, sx0:sx1][:, :, None] * (glow_alpha * alpha)
        roi_f = np.clip(roi.astype(np.float32) + ga * np.array(glow_bgr, np.float32), 0, 255)
        roi[:] = roi_f.astype(np.uint8)

    layer = roi.astype(np.float32)
    layer[om] = np.array(outline_bgr, np.float32)
    layer[em] = np.array(extrude_bgr, np.float32)

    yy_s = np.clip((yy[sy0:sy1] * ch - pad) / max(1.0, float(bh)), 0.0, 1.0)
    fill_sub = (np.array(top_bgr, np.float32)[None, None, :] * (1.0 - yy_s[:, :, None]) +
                np.array(bot_bgr, np.float32)[None, None, :] * yy_s[:, :, None])
    if sheen_phase is not None:
        sweep_pos = (sheen_phase % 1.4) - 0.2
        fill_sub = fill_sub + np.exp(-((diag[sy0:sy1, sx0:sx1] - sweep_pos) / 0.065) ** 2)[:, :, None] * 175.0
    if enchanted:
        wave = 0.5 + 0.5 * np.sin(wave_base[sy0:sy1, sx0:sx1] - (sheen_phase or 0.0) * 6.283)
        fill_sub = fill_sub * 0.72 + np.stack([230 * wave, 95 * wave, 255 * wave], axis=2) * 0.55

    if fill_sub.shape[1] == 1 and fm.shape[1] > 1:
        fill_sub = np.broadcast_to(fill_sub, (fm.shape[0], fm.shape[1], 3))
    layer[fm] = np.clip(fill_sub, 0, 255)[fm]

    m_any = om | em | fm
    if alpha >= 0.99:
        roi[m_any] = layer[m_any].astype(np.uint8)
    else:
        roi[m_any] = (roi[m_any].astype(np.float32) * (1.0 - alpha) + layer[m_any] * alpha).astype(np.uint8)
    return (bw, bh)


def measure_neo_text(text, font_px=24, font_path=None):
    f = _get_pil_font(font_px, font_path)
    if f is not None and _HAS_PIL:
        b = f.getbbox(text)
        return max(1, b[2] - b[0]), max(1, b[3] - b[1])
    return measure_voxel_text(text, max(2, font_px // 7))


def _render_neo_text_cached(text, font_px, color_bgr, shadow_bgr, stroke_px, has_glow, font_path):
    f = _get_pil_font(int(font_px * 2), font_path)
    bbox = f.getbbox(text)
    tw, th = max(2, bbox[2] - bbox[0]), max(2, bbox[3] - bbox[1])
    pad = max(8, stroke_px * 4 + (12 if has_glow else 4))
    cw, ch = tw + pad * 2, th + pad * 2
    pil_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    drw = ImageDraw.Draw(pil_img)
    tx, ty = pad - bbox[0], pad - bbox[1]
    fill = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    sh = (shadow_bgr[2], shadow_bgr[1], shadow_bgr[0], 235)
    if stroke_px > 0:
        drw.text((tx, ty), text, font=f, fill=fill, stroke_width=stroke_px * 2, stroke_fill=sh)
    else:
        drw.text((tx + 3, ty + 4), text, font=f, fill=(shadow_bgr[2], shadow_bgr[1], shadow_bgr[0], 200))
        drw.text((tx, ty), text, font=f, fill=fill)
    dw, dh = max(2, cw // 2), max(2, ch // 2)
    rgba = cv2.resize(np.array(pil_img, dtype=np.uint8), (dw, dh), interpolation=cv2.INTER_AREA)
    glow_a = (cv2.GaussianBlur(rgba[:, :, 3], (0, 0), 3.6).astype(np.float32) / 255.0) * 0.45 if has_glow else None
    return rgba[:, :, 2::-1].astype(np.float32), rgba[:, :, 3:4].astype(np.float32) / 255.0, glow_a, dw, dh, max(1, tw // 2), max(1, th // 2), pad // 2


def draw_neo_text(img, text, pos, font_px=24, color_bgr=(245, 248, 255), shadow_bgr=(10, 12, 18),
                  align="center", alpha=1.0, stroke_px=2, glow_bgr=None, font_path=None):
    if alpha <= 0.01 or not text:
        return (0, 0)
    f = _get_pil_font(int(font_px * 2), font_path)
    if f is None or not _HAS_PIL:
        return draw_voxel_text(img, text, pos, max(2, int(font_px // 7)), top_bgr=color_bgr, bot_bgr=color_bgr,
                               outline_bgr=shadow_bgr, align=align, alpha=alpha, glow_bgr=glow_bgr)
    key = (text, int(font_px), tuple(color_bgr), tuple(shadow_bgr), int(stroke_px), glow_bgr is not None, font_path or "auto")
    bgr_full, a_full, glow_full, dw, dh, bw, bh, pad_h = _TEXT_CACHE.get_or_set(
        key, lambda: _render_neo_text_cached(text, font_px, color_bgr, shadow_bgr, stroke_px, glow_bgr is not None, font_path)
    )
    cx, cy = int(pos[0]), int(pos[1])
    x0 = (cx - dw // 2) if align == "center" else ((cx - pad_h) if align == "left" else (cx - bw - pad_h))
    y0 = cy - dh // 2
    H, W = img.shape[:2]
    if x0 >= W or y0 >= H or x0 + dw <= 0 or y0 + dh <= 0:
        return (bw, bh)
    rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(W, x0 + dw), min(H, y0 + dh)
    sx0, sy0 = rx0 - x0, ry0 - y0
    sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)

    roi = img[ry0:ry1, rx0:rx1].astype(np.float32)
    if glow_full is not None and glow_bgr is not None:
        roi = np.clip(roi + glow_full[sy0:sy1, sx0:sx1][:, :, None] * alpha * np.array(glow_bgr, np.float32), 0, 255)
    a_sub = a_full[sy0:sy1, sx0:sx1] * alpha
    img[ry0:ry1, rx0:rx1] = np.clip(roi * (1.0 - a_sub) + bgr_full[sy0:sy1, sx0:sx1] * a_sub, 0, 255).astype(np.uint8)
    return (bw, bh)


# ==============================================================================
# 3. PROCEDURAL SHADED PIXEL-ART ICON ENGINE (17 ICONS + ENCHANTED GLINT)
# ==============================================================================
_ICON_SPEC = {
    "diamond_sword": {
        "grid": ["..............KK",".............KDC","............KDLK","...........KDLK.","..........KDLK..",".........KDLK...","........KDLK....","..KK...KDLK.....","..KCK.KDLK......","...KCKDLK.......","....KCCK........","...KWCKCK.......","..KWWK.KCK......",".KWWK...KK......",".KWK............","..K............."],
        "pal": {"K":(24,20,22),"D":(228,195,55),"L":(255,248,165),"C":(172,132,32),"W":(62,92,136)},
    },
    "golden_carrot": {
        "grid": ["..........KK.KK.",".........KGGKGGK",".........KGLLGK.","........KKGGKK..",".......KYYOKK...","......KYYLLOOK..",".....KYYLLOOOK..","....KYYLLOOKK...","...KYYLLOOK.....","..KYYLLOOK......",".KYYLLOOK.......",".KYYLOOK........","KYLLOOK.........","KYLOOK..........","KYOK............",".KK............."],
        "pal": {"K":(25,30,40),"G":(50,180,58),"Y":(60,225,255),"L":(160,250,255),"O":(24,155,235)},
    },
    "heart_full": {
        "grid": ["..KKKK....KKKK..",".KRRRRK..KRRRRK.","KRLLRRRK.KRRRRRK","KRLRRRRRKKRRRRRK","KRRRRRRRRRRRRRRK","KRRRRRRRRRRRRRDK","KRRRRRRRRRRRRRDK",".KRRRRRRRRRRRDK.","..KRRRRRRRRRDK..","...KRRRRRRRDK...","....KRRRRRDK....",".....KRRRDK.....","......KRDK......",".......KK......."],
        "pal": {"K":(20,14,24),"R":(75,45,244),"L":(200,190,255),"D":(40,20,155)},
    },
    "heart_half": {
        "grid": ["..KKKK....KKKK..",".KRRRRK..KGGGGK.","KRLLRRRK.KGGGGGK","KRLRRRRRKKGGGGGK","KRRRRRRRGGGGGGGK","KRRRRRRRGGGGGGDK","KRRRRRRRGGGGGGDK",".KRRRRRRGGGGGDK.","..KRRRRRGGGGDK..","...KRRRRGGGDK...","....KRRRGGDK....",".....KRRGDK.....","......KRDK......",".......KK......."],
        "pal": {"K":(20,14,24),"R":(75,45,244),"L":(200,190,255),"G":(48,44,58),"D":(32,28,40)},
    },
    "heart_empty": {
        "grid": ["..KKKK....KKKK..",".KGGGGK..KGGGGK.","KGGGGGGK.KGGGGGK","KGGGGGGGKKGGGGGK","KGGGGGGGGGGGGGGK","KGGGGGGGGGGGGGDK","KGGGGGGGGGGGGGDK",".KGGGGGGGGGGGDK.","..KGGGGGGGGGDK..","...KGGGGGGGDK...","....KGGGGGDK....",".....KGGGDK.....","......KGDK......",".......KK......."],
        "pal": {"K":(18,16,24),"G":(48,44,58),"D":(32,28,40)},
    },
    "emerald": {
        "grid": [".....KKKKKK.....","....KELLLLLK....","...KELLGGGGGK...","..KELLGGGGGGDK..","..KELGGGGGGDDK..","..KELGGGGGGDDK..","..KELGGGGGGDDK..","..KEGGGGGGGDDK..","..KEGGGGGGDDDK..","...KEDDDDDDDK...","....KEDDDDDK....",".....KKKKKK....."],
        "pal": {"K":(18,28,22),"G":(95,222,72),"L":(185,255,165),"E":(55,175,45),"D":(38,122,32)},
    },
    "ender_pearl": {
        "grid": ["....KKKKKK....","..KKDDDDDDKK..",".KDDTTTTTTDDK.",".KDTLLTTTTTDK.","KDTLWWTTTTDDDK","KDTTTTCCCCTDDK","KDTTTCCCCCCDDK","KDTTTCCCCCCDDK","KDDDDCCCCCCDDK",".KDDDDCCCDDDK.",".KDDDDDDDDDDK.","..KKDDDDDDKK..","....KKKKKK...."],
        "pal": {"K":(18,20,14),"D":(58,52,14),"T":(132,128,32),"C":(198,215,68),"L":(225,245,150),"W":(245,255,230)},
    },
    "music_disc": {
        "grid": ["....KKKKKK....","..KKDDDDDDKK..",".KDGGGGGGGGDK.",".KDGDDDDDDGDK.","KDGDKKKKKKDGDK","KDGDKCCCCKDGDK","KDGDKCKKKKDGDK","KDGDKCCCCKDGDK","KDGDKKKKKKDGDK",".KDGDDDDDDGDK.",".KDGGGGGGGGDK.","..KKDDDDDDKK..","....KKKKKK...."],
        "pal": {"K":(14,14,18),"D":(44,42,54),"G":(82,78,98),"C":(90,230,255)},
    },
    "crown": {
        "grid": ["..KK......KK......KK..",".KYYK....KYYK....KYYK.","KYYYYK..KYYYYK..KYYYYK","KYYLYYKKYYLYYKKYYLYYYK","KYYYYYYYYYYYYYYYYYYYYK","KYYRYYYYYYCYYYYYYRYYYK","KYYYYYYYYYYYYYYYYYYYYK","KDDDDDDDDDDDDDDDDDDDDK","KKKKKKKKKKKKKKKKKKKKKK"],
        "pal": {"K":(24,20,18),"Y":(48,212,255),"L":(165,248,255),"D":(24,140,198),"R":(65,55,245),"C":(235,215,55)},
    },
    "bell": {
        "grid": ["......KKKK......",".....KYYYYK.....","....KYLLLLYK....","....KYYYYYYK....","...KYYYYYYYYK...","...KYYLYYYYDK...","...KYYYYYYYDK...","..KYYYYYYYYDDK..","..KYYYYYYYYDDK..",".KYYYYYYYYYYDDK.",".KKKKKKKKKKKKKK.","......KDDK......",".......KK......."],
        "pal": {"K":(26,26,32),"Y":(45,208,255),"L":(150,242,255),"D":(25,138,205)},
    },
    "cursor": {
        "grid": [".KK.............",".KWK............",".KWWK...........",".KWWWK..........",".KWWWWK.........",".KWWWWWK........",".KWWWWWWK.......",".KWWWWWWWK......",".KWWWWWWWWK.....",".KWWWWWKKKK.....",".KWWKWWK........",".KWK.KWWK.......",".KK..KWWK.......","......KWWK......","......KKKK......"],
        "pal": {"K":(16,18,24),"W":(248,250,255)},
    },
    "steve_head": {
        "grid": ["KKKKKKKKKK","KHHHHHHHHK","KHHHHHHHHK","KHSSSSSSHK","KSSSSSSSSK","KSWESSSEWK","KSSSDDDSSK","KSSSMMMSSK","KSSSSSSSSK","KKKKKKKKKK"],
        "pal": {"K":(18,20,26),"H":(34,52,82),"S":(135,172,220),"W":(248,248,248),"E":(165,72,46),"D":(108,140,185),"M":(82,108,152)},
    },
    "pig_head": {
        "grid": ["KKKKKKKKKK","KPPPPPPPPK","KPPPPPPPPK","KWKPPPPKWK","KPPNNNNPPK","KPKNNNNKPK","KPPNNNNPPK","KPPPPPPPPK","KDDDDDDDDK","KKKKKKKKKK"],
        "pal": {"K":(22,16,26),"P":(175,158,248),"W":(248,248,252),"N":(198,185,255),"D":(142,118,218)},
    },
    "tnt": {
        "grid": ["KKKKKKKKKKKK","KRRRRRRRRRRK","KRRRRRRRRRRK","KRRRRRRRRRRK","KWWWWWWWWWWK","KWTWWKWWWTWK","KWKWKKWKWWKW","KWWWWWWWWWWK","KRRRRRRRRRRK","KRRRRRRRRRRK","KDRRRRRRRRDK","KKKKKKKKKKKK"],
        "pal": {"K":(18,16,22),"R":(42,46,218),"D":(28,32,165),"W":(242,244,248),"T":(35,35,45)},
    },
    "nether_star": {
        "grid": ["......KK......",".....KWWK.....","....KWLLWK....",".KK.KWCCWK.KK.","KWWKKLCCCKKWWK",".KWLCCCCCCLWK.","..KCCCCCCCCK..",".KWLCCCCCCLWK.","KWWKKLCCCKKWWK",".KK.KWCCWK.KK.","....KWLLWK....",".....KWWK.....","......KK......"],
        "pal": {"K":(28,18,36),"W":(255,252,255),"L":(255,215,248),"C":(235,135,255)},
    },
    "love_potion": {
        "grid": ["....KKKK....","....KWWK....",".....KK.....","...KGGGGK...","..KPPPPPPK..",".KPPPLLLPPK.","KPPLLLLLPPPK","KPPPPPPPPPPK","KPPPPPPPPDDK",".KPPPPPPDDK.","..KDDDDDDK..","...KKKKKK..."],
        "pal": {"K":(22,16,28),"W":(135,165,210),"G":(215,225,240),"P":(155,75,245),"L":(225,180,255),"D":(105,40,185)},
    },
    "fire": {
        "grid": ["......KK......",".....KYYK.....","....KYYYYK....","...KYYOOYYK...","..KYYOYYOYYK..",".KYYOYYYYOYYK.",".KYOOYWWYOOYK.","KYOYYWWWWYYOYK","KYOOYWWWWYOOYK",".KROOOOOOOORK.","..KRROOOORRK..","...KKKKKKKK..."],
        "pal": {"K":(24,18,18),"R":(45,65,235),"O":(40,140,255),"Y":(60,225,255),"W":(190,252,255)},
    },
}
_ICON_RAW = {}


def _get_icon_bgra(name):
    if name not in _ICON_RAW:
        g, pal = _ICON_SPEC[name]["grid"], _ICON_SPEC[name]["pal"]
        arr = np.zeros((len(g), len(g[0]), 4), dtype=np.uint8)
        for y, row in enumerate(g):
            for x, ch in enumerate(row):
                if ch != ".":
                    arr[y, x] = (*pal[ch], 255)
        _ICON_RAW[name] = arr
    return _ICON_RAW[name]


def _get_icon_scaled_and_glow(name, target_px, ang_q, sw, sh, need_glow):
    scaled = cv2.resize(_get_icon_bgra(name), (sw, sh), interpolation=cv2.INTER_NEAREST)
    if abs(ang_q) > 0.5:
        diag = int(math.ceil(math.hypot(sw, sh))) + 4
        pad_img = np.zeros((diag, diag, 4), np.uint8)
        ox, oy = (diag - sw) // 2, (diag - sh) // 2
        pad_img[oy:oy + sh, ox:ox + sw] = scaled
        M = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), ang_q, 1.0)
        scaled = cv2.warpAffine(pad_img, M, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0, 0))
    gh, gw = scaled.shape[:2]
    pad = 10 if need_glow else 3
    cw, ch = gw + pad * 2, gh + pad * 2
    g_blur = None
    if need_glow:
        am_full = np.zeros((ch, cw), np.float32)
        am_full[pad:pad + gh, pad:pad + gw] = scaled[:, :, 3].astype(np.float32) / 255.0
        g_blur = cv2.GaussianBlur(am_full, (0, 0), max(2.2, target_px * 0.16))
    return scaled, gh, gw, pad, cw, ch, g_blur


def draw_pixel_icon(img, name, cx, cy, target_px=32, angle_deg=0.0, squash=(1.0, 1.0),
                    enchanted=False, t=0.0, glow_bgr=None, glow_alpha=0.45, alpha=1.0, shadow=True):
    if alpha <= 0.01 or name not in _ICON_SPEC:
        return
    base = _get_icon_bgra(name)
    ih, iw = base.shape[:2]
    sc = max(1.0, float(target_px) / max(ih, iw))
    sw, sh = max(4, int(round(iw * sc * squash[0]))), max(4, int(round(ih * sc * squash[1])))
    ang_q = round(angle_deg / 3.0) * 3.0 if abs(angle_deg) > 0.5 else 0.0

    scaled_ro, gh, gw, pad, cw, ch, g_blur = _ICON_CACHE_SC.get_or_set(
        (name, int(target_px), ang_q, sw, sh, glow_bgr is not None),
        lambda: _get_icon_scaled_and_glow(name, target_px, ang_q, sw, sh, glow_bgr is not None)
    )
    scaled = scaled_ro.copy() if enchanted else scaled_ro
    if enchanted:
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        wave = (0.5 + 0.5 * np.sin((xx * 0.25 + yy * 0.28) - t * 7.5)) ** 2.2
        glint = np.stack([240 * wave, 85 * wave, 255 * wave], axis=2)
        bgr = scaled[:, :, :3].astype(np.float32)
        scaled[:, :, :3] = np.where(scaled[:, :, 3:4] > 0, np.clip(bgr * 0.78 + glint * 0.65, 0, 255), bgr).astype(np.uint8)

    x0, y0 = int(cx) - cw // 2, int(cy) - ch // 2
    H, W = img.shape[:2]
    if x0 >= W or y0 >= H or x0 + cw <= 0 or y0 + ch <= 0:
        return
    rx0, ry0, rx1, ry1 = max(0, x0), max(0, y0), min(W, x0 + cw), min(H, y0 + ch)
    sx0, sy0 = rx0 - x0, ry0 - y0
    sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)

    roi = img[ry0:ry1, rx0:rx1].astype(np.float32)
    if g_blur is not None and glow_bgr is not None and glow_alpha > 0.01:
        roi = np.clip(roi + g_blur[sy0:sy1, sx0:sx1][:, :, None] * (glow_alpha * alpha) * np.array(glow_bgr, np.float32), 0, 255)
    if shadow:
        off = max(2, int(target_px * 0.08))
        ox0, oy0 = x0 + pad + off, y0 + pad + off
        ix0, iy0, ix1, iy1 = max(rx0, ox0), max(ry0, oy0), min(rx1, ox0 + gw), min(ry1, oy0 + gh)
        if ix1 > ix0 and iy1 > iy0:
            sa = (scaled[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0, 3:4].astype(np.float32) / 255.0) * (0.48 * alpha)
            roi[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0] *= (1.0 - sa)

    ox0, oy0 = x0 + pad, y0 + pad
    ix0, iy0, ix1, iy1 = max(rx0, ox0), max(ry0, oy0), min(rx1, ox0 + gw), min(ry1, oy0 + gh)
    if ix1 > ix0 and iy1 > iy0:
        sub = scaled[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]
        fa = (sub[:, :, 3:4].astype(np.float32) / 255.0) * alpha
        r_sl = roi[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
        roi[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0] = r_sl * (1.0 - fa) + sub[:, :, :3].astype(np.float32) * fa
    img[ry0:ry1, rx0:rx1] = np.clip(roi, 0, 255).astype(np.uint8)


# ==============================================================================
# 4. 2040 FROSTED OBSIDIAN-GLASS CONTAINER & SAKUGA ANIME VFX
# ==============================================================================
def _build_panel_geom(w, h, radius, pad):
    cw, ch = w + pad * 2, h + pad * 2
    r = max(1.0, min(float(radius), w * 0.5, h * 0.5))
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    cx, cy = pad + w * 0.5, pad + h * 0.5
    qx, qy = np.abs(xx + 0.5 - cx) - (w * 0.5 - r), np.abs(yy + 0.5 - cy) - (h * 0.5 - r)
    dist = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2) + np.minimum(np.maximum(qx, qy), 0.0) - r
    mask_f = np.clip(0.5 - dist, 0.0, 1.0)
    sh_dist = np.clip(1.0 - np.maximum(0.0, dist + 2.0) / 14.0, 0.0, 1.0) ** 2.1
    sh_shift = np.roll(sh_dist, shift=min(4, ch - 1), axis=0) * (1.0 - mask_f * 0.65)
    yy_rel = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    rim = np.clip(1.2 - np.abs(dist + 1.0), 0.0, 1.0) * np.clip(1.3 - yy_rel * 2.2, 0.15, 1.0)
    return cw, ch, mask_f, sh_shift, yy_rel, rim, (xx * 0.65 + yy * 0.75) / max(1.0, float(cw + ch)), np.arctan2(yy - ch * 0.5, xx - cw * 0.5), np.clip(1.6 - np.abs(dist + 0.6), 0.0, 1.0)


def draw_glass_panel(img, x, y, w, h, radius=14, tint_bgr=(22, 18, 16), bg_alpha=0.76,
                     border_bgr=(255, 220, 90), accent_bgr=(255, 220, 90), blur_sigma=10.0,
                     sheen_phase=None, pulse_phase=None, corner_brackets=True,
                     shadow=True, alpha=1.0):
    if alpha <= 0.01 or w < 6 or h < 6:
        return
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    pad = 16 if shadow else 5
    cw, ch, mask_f, sh_shift, yy_rel, rim, diag, ang, rim_ring = _PANEL_CACHE.get_or_set(
        (w, h, int(round(radius)), pad), lambda: _build_panel_geom(w, h, radius, pad)
    )
    ox, oy = x - pad, y - pad
    H, W = img.shape[:2]
    if ox >= W or oy >= H or ox + cw <= 0 or oy + ch <= 0:
        return
    rx0, ry0, rx1, ry1 = max(0, ox), max(0, oy), min(W, ox + cw), min(H, oy + ch)
    sx0, sy0 = rx0 - ox, ry0 - oy
    sx1, sy1 = sx0 + (rx1 - rx0), sy0 + (ry1 - ry0)

    roi_u8 = img[ry0:ry1, rx0:rx1]
    roi_orig = roi_u8.astype(np.float32)
    if shadow:
        roi_orig *= (1.0 - sh_shift[sy0:sy1, sx0:sx1][:, :, None] * (0.52 * alpha))

    if blur_sigma > 0.5:
        rh, rw = roi_u8.shape[:2]
        sm_b = cv2.GaussianBlur(cv2.resize(roi_u8, (max(4, rw // 3), max(4, rh // 3)), interpolation=cv2.INTER_AREA), (0, 0), max(1.0, blur_sigma * 0.35))
        blurred = cv2.resize(sm_b, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        blurred = roi_orig.copy()

    glass_col = np.array(tint_bgr, np.float32)[None, None, :] + (1.0 - yy_rel[sy0:sy1, :, None]) * np.array([26.0, 24.0, 22.0], np.float32)[None, None, :]
    glass_mix = blurred * (1.0 - bg_alpha) + glass_col * bg_alpha
    if sheen_phase is not None:
        sweep = (sheen_phase % 1.6) - 0.25
        glass_mix += np.exp(-((diag[sy0:sy1, sx0:sx1] - sweep) / 0.055) ** 2)[:, :, None] * 58.0
    glass_mix += rim[sy0:sy1, sx0:sx1][:, :, None] * (np.array(border_bgr, np.float32)[None, None, :] * 0.42 + 45.0)
    if pulse_phase is not None:
        targ = (pulse_phase * 2.4) % (2.0 * math.pi) - math.pi
        dang = np.abs(np.arctan2(np.sin(ang[sy0:sy1, sx0:sx1] - targ), np.cos(ang[sy0:sy1, sx0:sx1] - targ)))
        glass_mix += (np.exp(-(dang / 0.45) ** 2) * rim_ring[sy0:sy1, sx0:sx1])[:, :, None] * np.array(accent_bgr, np.float32)[None, None, :] * 0.85

    m_a = mask_f[sy0:sy1, sx0:sx1][:, :, None] * alpha
    roi_out = np.clip(roi_orig * (1.0 - m_a) + np.clip(glass_mix, 0, 255) * m_a, 0, 255).astype(np.uint8)

    if corner_brackets and w >= 48 and h >= 28:
        blen = max(6, min(14, min(w, h) // 4))
        bc = tuple(int(lerp(c, 255, 0.25)) for c in accent_bgr)
        ov = roi_out.copy()
        lx0, ly0 = pad - sx0, pad - sy0
        lx1, ly1 = lx0 + w, ly0 + h
        for (px, py, dx, dy) in [(lx0 + 2, ly0 + 2, 1, 1), (lx1 - 2, ly0 + 2, -1, 1), (lx0 + 2, ly1 - 2, 1, -1), (lx1 - 2, ly1 - 2, -1, -1)]:
            cv2.line(ov, (px, py), (px + dx * blen, py), bc, 2, cv2.LINE_AA)
            cv2.line(ov, (px, py), (px, py + dy * blen), bc, 2, cv2.LINE_AA)
        roi_out = cv2.addWeighted(ov, 0.72 * alpha, roi_out, 1.0 - 0.72 * alpha, 0.0)
    img[ry0:ry1, rx0:rx1] = roi_out


def _blend_roi_poly(img, pts, fill_bgr, border_bgr, alpha, border_px=2):
    if alpha <= 0.01:
        return
    H, W = img.shape[:2]
    x0, y0 = max(0, int(pts[:, 0].min()) - 6), max(0, int(pts[:, 1].min()) - 6)
    x1, y1 = min(W, int(pts[:, 0].max()) + 6), min(H, int(pts[:, 1].max()) + 6)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    lpts = pts - np.array([x0, y0], np.int32)
    cv2.fillConvexPoly(ov, lpts, fill_bgr, cv2.LINE_AA)
    if border_bgr is not None:
        cv2.polylines(ov, [lpts], True, border_bgr, border_px, cv2.LINE_AA)
    img[y0:y1, x0:x1] = cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0.0)


def _blend_roi_circle(img, cx, cy, rad, col_bgr, thick, alpha):
    if alpha <= 0.01 or rad <= 1:
        return
    H, W = img.shape[:2]
    pad = rad + thick + 4
    x0, y0, x1, y1 = max(0, int(cx - pad)), max(0, int(cy - pad)), min(W, int(cx + pad)), min(H, int(cy + pad))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    cv2.circle(ov, (int(cx - x0), int(cy - y0)), rad, col_bgr, thick, cv2.LINE_AA)
    img[y0:y1, x0:x1] = cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0.0)


def _blend_roi_lines(img, pts_pairs, col_bgr, thick, alpha):
    if alpha <= 0.01 or not pts_pairs:
        return
    H, W = img.shape[:2]
    xs, ys = [p[0] for pair in pts_pairs for p in pair], [p[1] for pair in pts_pairs for p in pair]
    pad = thick + 14
    x0, y0, x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad), min(W, int(max(xs)) + pad), min(H, int(max(ys)) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = roi.copy()
    for p0, p1 in pts_pairs:
        cv2.line(ov, (int(p0[0] - x0), int(p0[1] - y0)), (int(p1[0] - x0), int(p1[1] - y0)), col_bgr, thick, cv2.LINE_AA)
    cv2.circle(ov, (int(pts_pairs[0][0][0] - x0), int(pts_pairs[0][0][1] - y0)), max(4, thick * 2), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(ov, (int(pts_pairs[0][0][0] - x0), int(pts_pairs[0][0][1] - y0)), max(8, thick * 4), col_bgr, thick, cv2.LINE_AA)
    img[y0:y1, x0:x1] = cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0.0)


def draw_arc_slash(img, center_xy, radius, start_deg, sweep_deg, prog, color_bgr=(255, 225, 85), thickness=18, sparks=True):
    if prog <= 0.0 or prog >= 1.0:
        return
    cx, cy, rad = int(center_xy[0]), int(center_xy[1]), int(max(20, radius))
    pad = rad + thickness * 2 + 24
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(W, cx + pad), min(H, cy + pad)
    if x1 <= x0 or y1 <= y0:
        return
    rw, rh, lcx, lcy = x1 - x0, y1 - y0, cx - x0, cy - y0
    head_t, tail_t, fade = ease_out_expo(min(1.0, prog * 1.45)), smoothstep(0.18, 1.0, prog), 1.0 - smoothstep(0.65, 1.0, prog)
    if head_t <= tail_t + 0.02:
        return
    ang0, ang1 = math.radians(start_deg + tail_t * sweep_deg), math.radians(start_deg + head_t * sweep_deg)
    angs = np.linspace(ang0, ang1, 24)
    pts_o, pts_i = [], []
    for k, a in enumerate(angs):
        u = k / 23.0
        tk = thickness * (math.sin(u * math.pi) ** 0.75) * (0.5 + 0.5 * u) * (1.0 - 0.35 * tail_t)
        ca, sa = math.cos(a), math.sin(a)
        pts_o.append([int(lcx + ca * (rad + tk * 0.65)), int(lcy + sa * (rad + tk * 0.65))])
        pts_i.append([int(lcx + ca * (rad - tk * 0.45)), int(lcy + sa * (rad - tk * 0.45))])
    mc = np.zeros((rh, rw), np.float32)
    cv2.fillPoly(mc, [np.array(pts_o + pts_i[::-1], np.int32)], 1.0)
    halo = cv2.GaussianBlur(mc, (0, 0), max(3.0, thickness * 0.50))
    roi = img[y0:y1, x0:x1].astype(np.float32)
    roi += halo[:, :, None] * np.array(color_bgr, np.float32)[None, None, :] * (1.15 * fade) + mc[:, :, None] * (242.0 * fade)
    if sparks:
        rng = np.random.default_rng(abs(int(start_deg * 10)) + abs(int(radius)))
        for _ in range(10):
            sak = lerp(ang0, ang1, float(rng.uniform(0.3, 1.0)))
            srk = rad + float(rng.uniform(-0.3, 0.8)) * thickness + prog * 28.0 * float(rng.uniform(0.4, 1.2))
            sxk, syk = int(lcx + math.cos(sak) * srk), int(lcy + math.sin(sak) * srk)
            if 2 <= sxk < rw - 2 and 2 <= syk < rh - 2:
                cv2.circle(roi, (sxk, syk), max(1, int(3 * (1.0 - prog))), (255, 255, 255), -1, cv2.LINE_AA)
    img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def draw_speed_lines_2040(img, center_xy, intensity, t, color_bgr=(255, 235, 175)):
    if intensity <= 0.02:
        return
    H, W = img.shape[:2]
    hw, hh = W // 2, H // 2
    cx, cy = int(center_xy[0] * 0.5), int(center_xy[1] * 0.5)
    ov_h = np.zeros((hh, hw, 3), np.uint8)
    rng = np.random.default_rng(abs(int(t * 24.0)) + 17)
    max_r, min_r = math.hypot(hw, hh) * 0.75, min(hw, hh) * lerp(0.38, 0.24, clamp01(intensity))
    vs = clamp01(intensity) * 0.65
    w_col, c_col = tuple(int(255 * vs) for _ in range(3)), tuple(int(v * vs) for v in color_bgr)
    for k in range(int(42 * clamp01(intensity))):
        ang = float(rng.uniform(0.0, 6.28318))
        r0, sp = min_r * float(rng.uniform(0.85, 1.25)), float(rng.uniform(0.008, 0.022))
        pts = np.array([[int(cx + math.cos(ang) * r0), int(cy + math.sin(ang) * r0)],
                        [int(cx + math.cos(ang - sp) * max_r), int(cy + math.sin(ang - sp) * max_r)],
                        [int(cx + math.cos(ang + sp) * max_r), int(cy + math.sin(ang + sp) * max_r)]], np.int32)
        cv2.fillConvexPoly(ov_h, pts, w_col if k % 3 == 0 else c_col, cv2.LINE_AA)
    cv2.add(img, cv2.resize(ov_h, (W, H), interpolation=cv2.INTER_LINEAR), dst=img)


def apply_chromatic_aberration(img, shift_px=6):
    s = int(round(shift_px))
    if s <= 0:
        return
    b, g, r = cv2.split(img)
    r_sh, b_sh = np.roll(r, s, axis=1), np.roll(b, -s, axis=1)
    r_sh[:, :s], b_sh[:, -s:] = r[:, :s], b[:, -s:]
    img[:] = cv2.merge([b_sh, g, r_sh])


def draw_radial_zoom_blur(img, center_xy, strength=0.35, taps=5):
    """Fast C-accelerated radial impact zoom blur around impact point (for punches/bonks)."""
    if strength <= 0.02 or center_xy is None:
        return
    H, W = img.shape[:2]
    hw, hh = W // 2, H // 2
    small = cv2.resize(img, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    cx, cy = float(center_xy[0]) * 0.5, float(center_xy[1]) * 0.5
    acc = small.copy()
    for k in range(1, taps):
        sc = 1.0 + k * 0.018 * clamp01(strength)
        M = np.array([[sc, 0.0, cx * (1.0 - sc)], [0.0, sc, cy * (1.0 - sc)]], dtype=np.float32)
        acc += cv2.warpAffine(small, M, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    acc *= (1.0 / float(taps))
    blurred = cv2.resize(np.clip(acc, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    a = clamp01(strength) * 0.65
    img[:] = cv2.addWeighted(blurred, a, img, 1.0 - a, 0.0)


# ==============================================================================
# 5. THE 2040 MINECRAFT YOUTUBE UI / UX COMPONENT SUITE
# ==============================================================================
def draw_kinetic_hook_title(img, t, t_start, t_end, title_words, subtitle="",
                            accent_bgr=(75, 228, 255), sub_bgr=(225, 130, 255), cy_ratio=0.22):
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 380.0, 17.5, 0.30)
    if not vis or sc <= 0.02:
        return
    H, W = img.shape[:2]
    s, cy = _ui_scale(W, H), int(H * cy_ratio)
    px_sz, gap = max(4, int(round(7.5 * s))), int(24 * s)
    widths = [measure_voxel_text(w, px_sz)[0] for w in title_words]
    total_w = sum(widths) + gap * max(0, len(title_words) - 1)
    rib_w, rib_h = int(min(W * 0.92, max(440 * s, total_w + 128 * s)) * clamp01(ent * 1.1) * ex), int(76 * s * ex)
    if rib_w > 30 and rib_h > 10:
        cx, skew = W // 2, int(26 * s)
        pts = np.array([[cx - rib_w // 2 + skew, cy - rib_h // 2], [cx + rib_w // 2 + skew, cy - rib_h // 2],
                        [cx + rib_w // 2 - skew, cy + rib_h // 2], [cx - rib_w // 2 - skew, cy + rib_h // 2]], np.int32)
        _blend_roi_poly(img, pts, (20, 16, 24), accent_bgr, 0.72 * ex, max(2, int(2.5 * s)))

    x_cur = W // 2 - total_w // 2
    for idx, word in enumerate(title_words):
        w_dt = t - (t_start + idx * 0.11)
        if w_dt > 0.0:
            sp = spring_eval(w_dt, 460.0, 16.0)
            ps_w = max(3, int(round(px_sz * lerp(2.1, 1.0, clamp01(sp)) * ex)))
            w_cx = x_cur + widths[idx] // 2
            is_acc = word.upper() in ("VS.", "VS", "CARROT", "LOVE", "BOSS", "PIG")
            top_c, bot_c = ((195, 252, 255), sub_bgr) if is_acc else ((255, 255, 255), accent_bgr)
            draw_voxel_text(img, word, (w_cx, cy), px_size=ps_w, top_bgr=top_c, bot_bgr=bot_c,
                            extrude_bgr=(28, 22, 42), outline_bgr=(12, 10, 16),
                            alpha=clamp01(w_dt / 0.08) * ex, sheen_phase=(t - t_start) * 0.95 - idx * 0.25,
                            glow_bgr=bot_c, glow_alpha=0.38)
            if 0.04 <= w_dt <= 0.34:
                ru = (w_dt - 0.04) / 0.30
                _blend_roi_circle(img, w_cx, cy, int(lerp(14, 78, ease_out_expo(ru)) * s), bot_c, max(1, int((1.0 - ru) * 5 * s)), (1.0 - ru) * 0.55)
        x_cur += widths[idx] + gap

    if subtitle:
        sub_dt = t - (t_start + len(title_words) * 0.11 + 0.08)
        if sub_dt > 0.0:
            ssp = spring_eval(sub_dt, 340.0, 18.0) * ex
            fpx = max(13, int(19 * s))
            sw_txt, sh_txt = measure_neo_text(subtitle, fpx)
            pw, ph = sw_txt + int(42 * s), sh_txt + int(16 * s)
            px, py = W // 2 - pw // 2, cy + int(56 * s + (1.0 - ssp) * 18 * s)
            draw_glass_panel(img, px, py, pw, ph, radius=ph // 2, tint_bgr=(24, 18, 26), bg_alpha=0.80,
                             border_bgr=sub_bgr, accent_bgr=sub_bgr, blur_sigma=7.0, sheen_phase=(t - t_start) * 1.1,
                             corner_brackets=False, alpha=clamp01(ssp))
            draw_neo_text(img, subtitle, (W // 2, py + ph // 2), font_px=fpx, color_bgr=(255, 248, 255), alpha=clamp01(ssp), stroke_px=1, glow_bgr=sub_bgr)


def draw_vs_clash_banner(img, t, t_start, t_end, left_name="STEVE", right_name="LORD PIG",
                         left_icon="steve_head", right_icon="pig_head", left_bgr=(255, 210, 75), right_bgr=(180, 95, 255)):
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 390.0, 17.0, 0.22)
    if not vis or sc <= 0.03:
        return
    H, W = img.shape[:2]
    s, slide, cy, rib_h, rib_w = _ui_scale(W, H), 1.0 - clamp01(ent), int(H * 0.25), int(68 * _ui_scale(W, H)), int(W * 0.44)
    lx_off, rx_off = int(-slide * (rib_w + 80 * s)), int(slide * (rib_w + 80 * s))
    pts_l = np.array([[lx_off, cy - rib_h // 2], [W // 2 - int(22 * s) + lx_off, cy - rib_h // 2],
                      [W // 2 - int(48 * s) + lx_off, cy + rib_h // 2], [lx_off, cy + rib_h // 2]], np.int32)
    pts_r = np.array([[W // 2 + int(48 * s) + rx_off, cy - rib_h // 2], [W + rx_off, cy - rib_h // 2],
                      [W + rx_off, cy + rib_h // 2], [W // 2 + int(22 * s) + rx_off, cy + rib_h // 2]], np.int32)
    _blend_roi_poly(img, pts_l, (24, 20, 32), left_bgr, 0.84 * ex, max(2, int(2.5 * s)))
    _blend_roi_poly(img, pts_r, (28, 18, 30), right_bgr, 0.84 * ex, max(2, int(2.5 * s)))
    draw_pixel_icon(img, left_icon, int(W * 0.14) + lx_off, cy, target_px=int(42 * s), glow_bgr=left_bgr, glow_alpha=0.45, alpha=ex)
    draw_pixel_icon(img, right_icon, int(W * 0.86) + rx_off, cy, target_px=int(42 * s), glow_bgr=right_bgr, glow_alpha=0.45, alpha=ex)
    draw_voxel_text(img, left_name, (int(W * 0.29) + lx_off, cy), px_size=max(3, int(4.4 * s)), top_bgr=(255, 255, 255), bot_bgr=left_bgr, alpha=ex, sheen_phase=(t - t_start) * 1.4, glow_bgr=left_bgr)
    draw_voxel_text(img, right_name, (int(W * 0.71) + rx_off, cy), px_size=max(3, int(4.4 * s)), top_bgr=(255, 255, 255), bot_bgr=right_bgr, alpha=ex, sheen_phase=(t - t_start) * 1.4, glow_bgr=right_bgr)
    vs_dt = t - (t_start + 0.08)
    if vs_dt > 0.0:
        vs_ps = max(4, int(round(6.2 * s * lerp(1.9, 1.0, clamp01(spring_eval(vs_dt, 520.0, 15.0))) * ex)))
        draw_voxel_text(img, "VS", (W // 2, cy), px_size=vs_ps, top_bgr=(255, 255, 255), bot_bgr=(70, 225, 255),
                        alpha=ex, sheen_phase=vs_dt * 2.0, glow_bgr=(70, 225, 255), glow_alpha=0.65)


def draw_boss_bar_hud(img, t, name, hp, max_hp, ghost_hp=None, phase_cuts=(0.25, 0.5, 0.75),
                      icon="pig_head", accent_bgr=(185, 75, 255), danger_bgr=(55, 65, 255), y_ratio=0.055, alpha=1.0):
    if alpha <= 0.01:
        return
    H, W = img.shape[:2]
    s = _ui_scale(W, H)
    frac = clamp01(hp / max(1e-6, max_hp))
    g_frac = clamp01((hp if ghost_hp is None else max(hp, ghost_hp)) / max(1e-6, max_hp))
    low_hp = frac < 0.30
    bar_col = danger_bgr if low_hp else accent_bgr
    bw, bh = int(min(W * 0.72, 560 * s)), int(52 * s)
    bx, by = W // 2 - bw // 2 + (int(math.sin(t * 48.0) * 2.5 * s) if low_hp else 0), int(H * y_ratio)

    draw_glass_panel(img, bx, by, bw, bh, radius=int(12 * s), tint_bgr=(24, 16, 28), bg_alpha=0.82,
                     border_bgr=bar_col, accent_bgr=bar_col, blur_sigma=8.0, pulse_phase=t, corner_brackets=True, alpha=alpha)
    draw_pixel_icon(img, icon, bx + int(24 * s), by + bh // 2, target_px=int(26 * s), glow_bgr=bar_col, glow_alpha=0.55 if low_hp else 0.30, alpha=alpha)

    tx0, tx1 = bx + int(46 * s), bx + bw - int(18 * s)
    tw_bar = max(40, tx1 - tx0)
    draw_neo_text(img, name.upper(), (tx0, by + int(15 * s)), font_px=max(12, int(15 * s)), color_bgr=(245, 245, 255), align="left", alpha=alpha, stroke_px=1)
    draw_neo_text(img, f"{int(round(hp))} / {int(round(max_hp))}", (tx1, by + int(15 * s)), font_px=max(11, int(13 * s)), color_bgr=(215, 225, 255), align="right", alpha=alpha * 0.9, stroke_px=1)

    ty_b, th_b = by + int(29 * s), max(8, int(12 * s))
    cv2.rectangle(img, (tx0, ty_b), (tx0 + tw_bar, ty_b + th_b), (18, 16, 26), -1)
    cv2.rectangle(img, (tx0, ty_b), (tx0 + tw_bar, ty_b + th_b), (65, 58, 82), 1)
    gw, fw = int(tw_bar * g_frac), int(tw_bar * frac)
    if gw > 2:
        cv2.rectangle(img, (tx0 + 1, ty_b + 1), (tx0 + gw - 1, ty_b + th_b - 1), (225, 235, 255), -1)
    if fw > 2:
        xx = np.linspace(0.0, 1.0, fw - 2, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, th_b - 2, dtype=np.float32)[:, None]
        wave = 0.85 + 0.25 * np.sin(xx * 18.0 - t * 6.5)
        img[ty_b + 1:ty_b + th_b - 1, tx0 + 1:tx0 + fw - 1] = np.clip(np.array(bar_col, np.float32)[None, None, :] * wave[:, :, None] + (1.0 - yy[:, :, None]) * 82.0, 0, 255).astype(np.uint8)
        cv2.line(img, (tx0 + fw - 1, ty_b), (tx0 + fw - 1, ty_b + th_b), (255, 255, 255), 2, cv2.LINE_AA)
    for cut in phase_cuts:
        cv2.line(img, (tx0 + int(tw_bar * cut), ty_b), (tx0 + int(tw_bar * cut), ty_b + th_b), (14, 12, 20), 2)


def draw_diegetic_health_plate(img, screen_xy, depth_z, name, hp, max_hp, ghost_hp=None,
                               status="", status_bgr=(90, 240, 140), avatar="steve_head", t=0.0, hit_flash=0.0):
    if screen_xy is None:
        return
    H, W = img.shape[:2]
    s = _ui_scale(W, H) * clamp01(0.68 + 0.45 * (5.0 / max(1.5, float(depth_z))) - 0.15)
    pw, ph = int(186 * s), int(44 * s)
    px, py = _clamp_box(int(screen_xy[0] - pw // 2), int(screen_xy[1] - ph - 14 * s), pw, ph, W, H, int(10 * s))
    border = (90, 95, 255) if hit_flash > 0.1 else status_bgr
    draw_glass_panel(img, px, py, pw, ph, radius=int(10 * s), tint_bgr=(35, 28, 120) if hit_flash > 0.1 else (20, 18, 26),
                     bg_alpha=0.80, border_bgr=border, accent_bgr=border, blur_sigma=6.0, corner_brackets=False)
    draw_pixel_icon(img, avatar, px + int(19 * s), py + ph // 2, target_px=int(24 * s), glow_bgr=border, glow_alpha=0.25)

    tx0, tx1 = px + int(37 * s), px + pw - int(10 * s)
    draw_neo_text(img, name.upper(), (tx0, py + int(14 * s)), font_px=max(10, int(12 * s)), color_bgr=(248, 250, 255), align="left", stroke_px=1)
    if status:
        draw_neo_text(img, status.upper(), (tx1, py + int(14 * s)), font_px=max(9, int(10 * s)), color_bgr=status_bgr, align="right", stroke_px=1)

    bx0, by0, bw, bh = tx0, py + int(25 * s), max(30, tx1 - tx0), max(6, int(9 * s))
    frac = clamp01(hp / max(1e-6, max_hp))
    g_frac = clamp01((hp if ghost_hp is None else max(hp, ghost_hp)) / max(1e-6, max_hp))
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (16, 16, 22), -1)
    if g_frac > frac:
        cv2.rectangle(img, (bx0 + 1, by0 + 1), (bx0 + int(bw * g_frac) - 1, by0 + bh - 1), (240, 245, 255), -1)
    fill_col = (75, 235, 115) if frac > 0.45 else ((45, 195, 255) if frac > 0.2 else (75, 70, 255))
    fw = int(bw * frac)
    if fw > 2:
        cv2.rectangle(img, (bx0 + 1, by0 + 1), (bx0 + fw - 1, by0 + bh - 1), fill_col, -1)
        cv2.line(img, (bx0 + 1, by0 + 1), (bx0 + fw - 1, by0 + 1), (255, 255, 255), 1)


def draw_speech_bubble_3d(img, anchor_xy, text, t, t_start, t_end, icon=None, accent_bgr=(75, 225, 255), typing_cps=34.0):
    if anchor_xy is None:
        return
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 410.0, 17.0, 0.20)
    if not vis or sc <= 0.03:
        return
    H, W = img.shape[:2]
    s, dt = _ui_scale(W, H), max(0.0, t - t_start)
    shown = text[:min(len(text), max(1, int(dt * typing_cps)))]
    fpx = max(13, int(17 * s))
    tw, th = measure_neo_text(text, fpx)
    pw, ph = int((tw + int(34 * s) + (int(32 * s) if icon else 0)) * clamp01(sc)), int((th + int(22 * s)) * clamp01(sc))
    if pw < 24 or ph < 18:
        return
    ax, ay = int(anchor_xy[0]), int(anchor_xy[1])
    bx, by = _clamp_box(ax - pw // 2, ay - ph - int(22 * s), pw, ph, W, H, int(12 * s))
    tx_tip = max(bx + int(14 * s), min(bx + pw - int(14 * s), ax))
    _blend_roi_poly(img, np.array([[tx_tip - int(8 * s), by + ph - 2], [tx_tip + int(8 * s), by + ph - 2], [ax, min(H - 6, by + ph + int(14 * s))]], np.int32), (22, 20, 28), accent_bgr, 0.80 * ex, 1)
    draw_glass_panel(img, bx, by, pw, ph, radius=int(12 * s), tint_bgr=(22, 20, 30), bg_alpha=0.84,
                     border_bgr=accent_bgr, accent_bgr=accent_bgr, blur_sigma=6.0, sheen_phase=dt * 1.4, corner_brackets=False, alpha=ex)
    tx_start = bx + int(16 * s)
    if icon:
        draw_pixel_icon(img, icon, bx + int(22 * s), int(by + ph // 2 + math.sin(dt * 12.0) * 2.0 * s), target_px=int(22 * s), glow_bgr=accent_bgr, glow_alpha=0.35, alpha=ex)
        tx_start += int(28 * s)
    draw_neo_text(img, shown, (tx_start, by + ph // 2), font_px=fpx, color_bgr=(252, 252, 255), align="left", alpha=ex, stroke_px=1)


def draw_damage_crit_popup(img, anchor_xy, text, t, t_start, duration=0.85, style="crit", icon=None):
    if anchor_xy is None:
        return
    dt = t - t_start
    if dt < 0.0 or dt > duration:
        return
    H, W = img.shape[:2]
    s, u = _ui_scale(W, H), dt / duration
    fade = 1.0 - smoothstep(0.68, 1.0, u)
    px = int(anchor_xy[0] + (28.0 * u if style == "crit" else 0.0) * s)
    py = int(anchor_xy[1] - (95.0 * u * (1.0 - 0.55 * u)) * s)
    pal = {
        "crit": ((255, 255, 255), (55, 195, 255), (55, 165, 255)),
        "dmg":  ((210, 220, 255), (75, 75, 255),  (60, 60, 255)),
        "love": ((255, 235, 255), (175, 95, 255), (165, 85, 255)),
        "dodge":((255, 255, 230), (245, 220, 65), (245, 210, 60)),
    }
    top_c, bot_c, glow_c = pal.get(style, pal["crit"])
    pop_scale = lerp(1.65, 1.0, clamp01(spring_eval(dt, 520.0, 14.0))) * (0.95 + 0.15 * fade)
    ps = max(3, int(round(5.2 * s * pop_scale)))
    draw_voxel_text(img, text, (px, py), px_size=ps, top_bgr=top_c, bot_bgr=bot_c, alpha=fade,
                    sheen_phase=dt * 2.2, enchanted=(style == "love"), glow_bgr=glow_c, glow_alpha=0.52)
    if icon:
        tw, _ = measure_voxel_text(text, ps)
        draw_pixel_icon(img, icon, px + tw // 2 + int(22 * s), py, target_px=int(24 * s * pop_scale),
                        angle_deg=math.sin(dt * 14.0) * 12.0, glow_bgr=glow_c, glow_alpha=0.45, alpha=fade)


def draw_combo_counter(img, t, combo, last_hit_t, pos="top_right", accent_bgr=(75, 215, 255)):
    dt = t - last_hit_t
    if combo <= 1 or dt < 0.0 or dt > 2.4:
        return
    H, W = img.shape[:2]
    s = _ui_scale(W, H)
    sc, fade = lerp(1.45, 1.0, clamp01(spring_eval(dt, 480.0, 15.0))), 1.0 - smoothstep(1.9, 2.4, dt)
    cx, cy = (int(W - 125 * s) if "right" in pos else int(125 * s)), int(115 * s)
    draw_voxel_text(img, f"{combo}x", (cx, cy), px_size=max(4, int(round(6.8 * s * sc))), top_bgr=(255, 255, 255), bot_bgr=accent_bgr,
                    alpha=fade, sheen_phase=dt * 2.5, glow_bgr=accent_bgr, glow_alpha=0.50)
    draw_neo_text(img, "COMBO!", (cx, cy + int(32 * s)), font_px=max(12, int(14 * s)), color_bgr=(255, 240, 190), alpha=fade, stroke_px=2, glow_bgr=accent_bgr)


def draw_hotbar_hud(img, t, slots, active_idx, prev_idx=None, switch_t=-99.0,
                    hp=20.0, max_hp=20.0, xp_level=42, xp_frac=0.72,
                    item_label="", damage_t=-99.0, alpha=1.0):
    if alpha <= 0.01:
        return
    H, W = img.shape[:2]
    s, n_slots = _ui_scale(W, H), len(slots)
    slot_sz, gap, pad_x, pad_y = int(46 * s), int(5 * s), int(12 * s), int(8 * s)
    bar_w, bar_h = n_slots * slot_sz + (n_slots - 1) * gap + pad_x * 2, slot_sz + pad_y * 2
    bx, by = W // 2 - bar_w // 2, H - bar_h - int(18 * s)

    draw_glass_panel(img, bx, by, bar_w, bar_h, radius=int(12 * s), tint_bgr=(18, 16, 24), bg_alpha=0.80,
                     border_bgr=(220, 195, 75), accent_bgr=(255, 225, 90), blur_sigma=8.0, pulse_phase=t * 0.6, corner_brackets=True, alpha=alpha)
    for i in range(n_slots):
        sx, sy = bx + pad_x + i * (slot_sz + gap), by + pad_y
        cv2.rectangle(img, (sx, sy), (sx + slot_sz, sy + slot_sz), (24, 22, 34), -1)
        cv2.rectangle(img, (sx, sy), (sx + slot_sz, sy + slot_sz), (58, 56, 76), 1)

    sw_dt = max(0.0, t - switch_t)
    sp = clamp01(spring_eval(sw_dt, 420.0, 20.0)) if sw_dt < 0.8 else 1.0
    sel_x = int(bx + pad_x + lerp(float(active_idx if prev_idx is None else prev_idx), float(active_idx), sp) * (slot_sz + gap)) - int(2 * s)
    sel_y, sel_w = by + pad_y - int(2 * s), slot_sz + int(4 * s)
    cv2.rectangle(img, (sel_x, sel_y), (sel_x + sel_w, sel_y + sel_w), (95, 235, 255), max(2, int(2.5 * s)))
    cv2.rectangle(img, (sel_x + 2, sel_y + 2), (sel_x + sel_w - 2, sel_y + sel_w - 2), (255, 255, 255), 1)

    for i, slot in enumerate(slots):
        if not slot:
            continue
        icon_name = slot.get("icon") if isinstance(slot, dict) else str(slot)
        ench = slot.get("enchanted", False) if isinstance(slot, dict) else False
        cnt = slot.get("count", 1) if isinstance(slot, dict) else 1
        sx, sy = bx + pad_x + i * (slot_sz + gap) + slot_sz // 2, by + pad_y + slot_sz // 2
        bsc = (1.0 + math.sin(min(1.0, sw_dt / 0.35) * math.pi) * 0.25) if (i == active_idx and sw_dt < 0.35) else 1.0
        draw_pixel_icon(img, icon_name, sx, sy, target_px=int(30 * s * bsc), enchanted=ench, t=t,
                        glow_bgr=(255, 210, 85) if i == active_idx else None, glow_alpha=0.35, alpha=alpha)
        if cnt > 1:
            draw_neo_text(img, str(cnt), (sx + slot_sz // 2 - int(4 * s), sy + slot_sz // 2 - int(7 * s)),
                          font_px=max(10, int(12 * s)), color_bgr=(255, 255, 255), align="right", alpha=alpha, stroke_px=1)

    xp_y, xp_h, xp_x0, xp_w = by - int(14 * s), max(6, int(7 * s)), bx + int(16 * s), bar_w - int(32 * s)
    cv2.rectangle(img, (xp_x0, xp_y), (xp_x0 + xp_w, xp_y + xp_h), (16, 20, 18), -1)
    cv2.rectangle(img, (xp_x0, xp_y), (xp_x0 + xp_w, xp_y + xp_h), (48, 72, 52), 1)
    fill_w = int(xp_w * clamp01(xp_frac))
    if fill_w > 2:
        cv2.rectangle(img, (xp_x0 + 1, xp_y + 1), (xp_x0 + fill_w - 1, xp_y + xp_h - 1), (95, 245, 85), -1)
        cv2.line(img, (xp_x0 + 1, xp_y + 1), (xp_x0 + fill_w - 1, xp_y + 1), (210, 255, 190), 1)
    draw_voxel_text(img, str(xp_level), (W // 2, xp_y - int(11 * s)), px_size=max(2, int(2.6 * s)),
                    top_bgr=(205, 255, 180), bot_bgr=(85, 235, 70), outline_bgr=(12, 22, 12),
                    alpha=alpha, glow_bgr=(85, 235, 70), glow_alpha=0.35)

    h_sz, h_gap, hx0, hy0 = int(17 * s), int(3 * s), bx + int(8 * s), xp_y - int(22 * s)
    dmg_dt, low_hp, hp_per_h = t - damage_t, (hp / max(1e-6, max_hp)) <= 0.30, max_hp / 10.0
    for i in range(10):
        jit = int(math.sin(dmg_dt * 65.0 + i * 1.3) * (1.0 - dmg_dt / 0.35) * 4 * s) if 0.0 <= dmg_dt < 0.35 else (int(math.sin(t * 24.0 + i * 1.1) * 2.0 * s) if low_hp else 0)
        lo, hi = i * hp_per_h, (i + 1) * hp_per_h
        h_icon = "heart_full" if hp >= hi - 0.25 else ("heart_half" if hp > lo + 0.25 else "heart_empty")
        draw_pixel_icon(img, h_icon, hx0 + i * (h_sz + h_gap) + h_sz // 2, hy0 + jit, target_px=h_sz,
                        glow_bgr=(70, 55, 255) if h_icon != "heart_empty" else None, glow_alpha=0.22, alpha=alpha)

    if item_label and sw_dt < 2.4:
        la = clamp01(sw_dt / 0.12) * (1.0 - smoothstep(1.8, 2.4, sw_dt)) * alpha
        if la > 0.02:
            draw_neo_text(img, item_label, (W // 2, hy0 - int(22 * s)), font_px=max(13, int(16 * s)),
                          color_bgr=(180, 250, 255), alpha=la, stroke_px=2, glow_bgr=(255, 215, 85))


def draw_item_inspection_card(img, anchor_xy, t, t_start, t_end, title, rarity="MYTHIC",
                              icon="golden_carrot", stats=None, lore="", accent_bgr=(60, 215, 255), side="right"):
    if anchor_xy is None:
        return
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 330.0, 18.0, 0.26)
    if not vis or sc <= 0.03:
        return
    H, W = img.shape[:2]
    s, dt = _ui_scale(W, H), max(0.0, t - t_start)
    cw, ch = int(265 * s), int((104 + len(stats or []) * 22) * s)
    ax, ay = int(anchor_xy[0]), int(anchor_xy[1])
    cx, cy = _clamp_box(ax + (int(74 * s) if side == "right" else -cw - int(74 * s)), ay - ch // 2 - int(35 * s), cw, ch, W, H, int(14 * s))

    tx_card, ty_card = (cx if cx > ax else cx + cw), cy + int(28 * s)
    elbow_x, p_prog = int(lerp(ax, tx_card, 0.45)), clamp01(dt / 0.25)
    segs = [((ax, ay), (int(lerp(ax, elbow_x, min(1.0, p_prog * 2))), int(lerp(ay, ty_card, min(1.0, p_prog * 2)))))]
    if p_prog > 0.5:
        segs.append(((elbow_x, ty_card), (int(lerp(elbow_x, tx_card, (p_prog - 0.5) * 2)), ty_card)))
    _blend_roi_lines(img, segs, accent_bgr, 2, 0.88 * ex)

    draw_glass_panel(img, cx, cy, cw, ch, radius=int(14 * s), tint_bgr=(18, 16, 26), bg_alpha=0.84,
                     border_bgr=accent_bgr, accent_bgr=accent_bgr, blur_sigma=9.0, sheen_phase=dt * 1.1, pulse_phase=t, corner_brackets=True, alpha=ex)
    box_x, box_y, box_sz = cx + int(14 * s), cy + int(14 * s), int(52 * s)
    cv2.rectangle(img, (box_x, box_y), (box_x + box_sz, box_y + box_sz), (28, 24, 42), -1)
    cv2.rectangle(img, (box_x, box_y), (box_x + box_sz, box_y + box_sz), accent_bgr, 1)
    draw_pixel_icon(img, icon, box_x + box_sz // 2, int(box_y + box_sz // 2 + math.sin(t * 4.5) * 3.0 * s),
                    target_px=int(38 * s), angle_deg=math.sin(t * 2.5) * 8.0, enchanted=True, t=t, glow_bgr=accent_bgr, glow_alpha=0.45, alpha=ex)

    tx0 = box_x + box_sz + int(12 * s)
    draw_neo_text(img, title.upper(), (tx0, box_y + int(14 * s)), font_px=max(12, int(15 * s)), color_bgr=(255, 250, 240), align="left", alpha=ex, stroke_px=1)
    draw_neo_text(img, f"[{rarity.upper()}]", (tx0, box_y + int(33 * s)), font_px=max(10, int(11 * s)), color_bgr=accent_bgr, align="left", alpha=ex, stroke_px=1, glow_bgr=accent_bgr)
    if lore:
        draw_neo_text(img, lore, (tx0, box_y + int(49 * s)), font_px=max(9, int(10 * s)), color_bgr=(195, 200, 220), align="left", alpha=ex * 0.85, stroke_px=0)

    sy_cur = box_y + box_sz + int(16 * s)
    for k_idx, (s_name, s_frac, s_val, s_col) in enumerate(stats or []):
        draw_neo_text(img, s_name.upper(), (cx + int(14 * s), sy_cur), font_px=max(10, int(11 * s)), color_bgr=(215, 220, 235), align="left", alpha=ex, stroke_px=0)
        draw_neo_text(img, str(s_val), (cx + cw - int(14 * s), sy_cur), font_px=max(10, int(11 * s)), color_bgr=s_col, align="right", alpha=ex, stroke_px=1)
        bx_s, bw_s, bh_s = cx + int(82 * s), cw - int(144 * s), max(6, int(7 * s))
        cv2.rectangle(img, (bx_s, sy_cur - bh_s // 2), (bx_s + bw_s, sy_cur + bh_s // 2), (32, 30, 44), -1)
        fill = int(bw_s * clamp01(s_frac) * ease_out_expo(clamp01((dt - 0.12 - k_idx * 0.08) / 0.45)))
        if fill > 1:
            cv2.rectangle(img, (bx_s, sy_cur - bh_s // 2), (bx_s + fill, sy_cur + bh_s // 2), s_col, -1)
        sy_cur += int(22 * s)


def draw_target_lock_reticle(img, anchor_xy, depth_z, t, t_start, t_end, label="LOCKED", accent_bgr=(60, 225, 255)):
    """Diegetic 3D holographic rotating scanner reticle with live rangefinder telemetry."""
    if anchor_xy is None:
        return
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 420.0, 16.0, 0.18)
    if not vis or sc <= 0.03:
        return
    H, W = img.shape[:2]
    s, cx, cy = _ui_scale(W, H), int(anchor_xy[0]), int(anchor_xy[1])
    rad = int(lerp(84, 42, clamp01(ent)) * s * (1.0 + 0.05 * math.sin(t * 10.0)))
    pad = rad + int(48 * s)
    x0, y0, x1, y1 = max(0, cx - pad), max(0, cy - pad), min(W, cx + pad), min(H, cy + pad)
    if x1 <= x0 or y1 <= y0:
        return
    roi, lcx, lcy, ang0 = img[y0:y1, x0:x1], cx - x0, cy - y0, (t - t_start) * 1.8
    ov = roi.copy()
    pts = np.array([[int(lcx + math.cos(ang0 + k * math.pi * 0.5) * rad),
                     int(lcy + math.sin(ang0 + k * math.pi * 0.5) * rad)] for k in range(4)], np.int32)
    cv2.polylines(ov, [pts], True, accent_bgr, max(1, int(2 * s)), cv2.LINE_AA)
    cv2.circle(ov, (lcx, lcy), int(rad * 0.65), (255, 255, 255), 1, cv2.LINE_AA)
    for k in range(4):
        a = k * math.pi * 0.5 + math.pi * 0.25
        cv2.line(ov, (int(lcx + math.cos(a) * rad * 0.85), int(lcy + math.sin(a) * rad * 0.85)),
                 (int(lcx + math.cos(a) * rad * 1.18), int(lcy + math.sin(a) * rad * 1.18)), accent_bgr, max(2, int(2 * s)), cv2.LINE_AA)
    img[y0:y1, x0:x1] = cv2.addWeighted(ov, 0.86 * ex, roi, 1.0 - 0.86 * ex, 0.0)
    draw_neo_text(img, f"{label} {depth_z:.1f}M", (cx, cy + rad + int(16 * s)),
                  font_px=max(10, int(11 * s)), color_bgr=accent_bgr, alpha=ex, stroke_px=1, glow_bgr=accent_bgr)


def draw_advancement_toast(img, t, t_start, t_end, title, subtitle, icon="golden_carrot",
                           header="ADVANCEMENT MADE!", accent_bgr=(70, 225, 255), pos="top_right"):
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 300.0, 17.5, 0.28)
    if not vis or sc <= 0.02:
        return
    H, W = img.shape[:2]
    s, dt = _ui_scale(W, H), max(0.0, t - t_start)
    tw_box, th_box, slide = int(min(W * 0.86, 330 * s)), int(66 * s), 1.0 - clamp01(ent)
    if pos == "top_right":
        tx, ty = W - tw_box - int(22 * s) + int(slide * (tw_box + 50 * s)), int(24 * s)
    elif pos == "top_center":
        tx, ty = W // 2 - tw_box // 2, int(20 * s - slide * (th_box + 40 * s))
    else:
        tx, ty = int(22 * s - slide * (tw_box + 50 * s)), int(24 * s)

    draw_glass_panel(img, tx, ty, tw_box, th_box, radius=int(14 * s), tint_bgr=(18, 20, 28), bg_alpha=0.84,
                     border_bgr=accent_bgr, accent_bgr=accent_bgr, blur_sigma=8.0, sheen_phase=dt * 1.2, pulse_phase=t, corner_brackets=True, alpha=ex)
    icx, icy = tx + int(34 * s), ty + th_box // 2
    cv2.ellipse(img, (icx, icy), (int(22 * s), int(22 * s)), -90, 0, int(360 * ease_out_expo(clamp01(dt / 0.55))), accent_bgr, max(2, int(2.5 * s)), cv2.LINE_AA)
    draw_pixel_icon(img, icon, icx, icy, target_px=int(28 * s), enchanted=True, t=t, glow_bgr=accent_bgr, glow_alpha=0.42, alpha=ex)
    draw_neo_text(img, header.upper(), (tx + int(68 * s), ty + int(20 * s)), font_px=max(10, int(12 * s)), color_bgr=accent_bgr, align="left", alpha=ex, stroke_px=1, glow_bgr=accent_bgr)
    draw_neo_text(img, title, (tx + int(68 * s), ty + int(38 * s)), font_px=max(13, int(16 * s)), color_bgr=(255, 255, 255), align="left", alpha=ex, stroke_px=1)
    draw_neo_text(img, subtitle, (tx + int(68 * s), ty + int(54 * s)), font_px=max(9, int(11 * s)), color_bgr=(195, 205, 225), align="left", alpha=ex * 0.9, stroke_px=0)


def draw_live_event_feed(img, t, events, pos="top_left"):
    H, W = img.shape[:2]
    s = _ui_scale(W, H)
    active = [(ts, ent, ex, icon, txt, acc) for ts, te, icon, txt, acc in events for vis, ent, ex, sc in [window_spring(t, ts, te, 340.0, 19.0, 0.22)] if vis and sc > 0.03]
    active.sort(key=lambda x: -x[0])
    y_cur, fpx = int(22 * s), max(11, int(13 * s))
    for ts, ent, ex, icon, txt, acc in active[:4]:
        tw, _ = measure_neo_text(txt, fpx)
        pw, ph = min(int(W * 0.48), tw + int(54 * s)), int(32 * s)
        slide = 1.0 - clamp01(ent)
        px = int(20 * s - slide * (pw + 40 * s)) if pos == "top_left" else int(W - pw - 20 * s + slide * (pw + 40 * s))
        draw_glass_panel(img, px, y_cur, pw, ph, radius=int(8 * s), tint_bgr=(18, 18, 26), bg_alpha=0.78, border_bgr=acc, accent_bgr=acc, blur_sigma=6.0, corner_brackets=False, alpha=ex)
        draw_pixel_icon(img, icon, px + int(18 * s), y_cur + ph // 2, target_px=int(18 * s), glow_bgr=acc, glow_alpha=0.30, alpha=ex)
        draw_neo_text(img, txt, (px + int(34 * s), y_cur + ph // 2), font_px=fpx, color_bgr=(245, 248, 255), align="left", alpha=ex, stroke_px=1)
        y_cur += int((ph + 8 * s) * ex)


def draw_chapter_pill(img, t, chapters, total_dur, y_ratio=0.028):
    if not chapters:
        return
    H, W = img.shape[:2]
    s = _ui_scale(W, H)
    cur_idx = max([i for i, (ct, _, _) in enumerate(chapters) if t >= ct] or [0])
    _, label, acc = chapters[cur_idx]
    txt = f"CH.{cur_idx + 1:02d}/{len(chapters):02d}  {label.upper()}"
    fpx = max(10, int(12 * s))
    tw, _ = measure_neo_text(txt, fpx)
    pw, ph = max(int(210 * s), tw + int(34 * s)), int(26 * s)
    px, py = W // 2 - pw // 2, int(H * y_ratio)
    draw_glass_panel(img, px, py, pw, ph, radius=ph // 2, tint_bgr=(16, 16, 22), bg_alpha=0.72,
                     border_bgr=acc, accent_bgr=acc, blur_sigma=5.0, corner_brackets=False, shadow=False, alpha=0.92)
    draw_neo_text(img, txt, (W // 2, py + ph // 2 - int(2 * s)), font_px=fpx, color_bgr=(240, 245, 255), alpha=0.95, stroke_px=1)
    bx0, bw_t, by_t = px + int(14 * s), pw - int(28 * s), py + ph - int(5 * s)
    cv2.line(img, (bx0, by_t), (bx0 + bw_t, by_t), (55, 55, 70), max(2, int(2 * s)))
    cv2.line(img, (bx0, by_t), (bx0 + int(bw_t * clamp01(t / max(1e-6, total_dur))), by_t), acc, max(2, int(2 * s)))


def extract_audio_spectrum(wav_path, fps=24, n_bars=12):
    import wave
    with wave.open(wav_path, "rb") as wf:
        sr, nch = wf.getframerate(), wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        raw = raw.reshape(-1, nch).mean(axis=1)
    hop, win = max(1, int(sr / fps)), max(512, max(1, int(sr / fps)) * 2)
    n_frames = max(1, len(raw) // hop)
    spec, hann, freqs = np.zeros((n_frames, n_bars), np.float32), np.hanning(win).astype(np.float32), np.fft.rfftfreq(win, 1.0 / sr)
    edges = np.geomspace(60.0, min(6500.0, sr * 0.45), n_bars + 1)
    for fi in range(n_frames):
        seg = raw[fi * hop:fi * hop + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        mag = np.abs(np.fft.rfft(seg * hann))
        for b in range(n_bars):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            spec[fi, b] = mag[m].mean() if m.any() else 0.0
    return np.clip(spec / (np.percentile(spec, 98) + 1e-6), 0.05, 1.0)


def draw_audio_spectrum(img, t, bpm=128.0, active=True, label="PIGSTEP 2040",
                        pos="bottom_left", envelope=None, fps=24, accent_bgr=(85, 235, 255), alpha=1.0):
    if not active or alpha <= 0.01:
        return
    H, W = img.shape[:2]
    s, n_bars = _ui_scale(W, H), (12 if envelope is None else envelope.shape[1])
    pw, ph = int(214 * s), int(54 * s)
    px = int(20 * s) if "left" in pos else W - pw - int(20 * s)
    py = H - ph - int(20 * s) if "bottom" in pos else int(24 * s)
    bp = beat_pulse(t, bpm, 4.0)
    draw_glass_panel(img, px, py, pw, ph, radius=int(12 * s), tint_bgr=(18, 16, 26), bg_alpha=0.80,
                     border_bgr=accent_bgr, accent_bgr=accent_bgr, blur_sigma=7.0, corner_brackets=False, alpha=alpha)
    draw_pixel_icon(img, "music_disc", px + int(25 * s), py + ph // 2, target_px=int(30 * s * (1.0 + 0.08 * bp)),
                    angle_deg=(t * 140.0) % 360.0, glow_bgr=accent_bgr, glow_alpha=0.35 + 0.25 * bp, alpha=alpha)
    draw_neo_text(img, label, (px + int(48 * s), py + int(14 * s)), font_px=max(9, int(11 * s)), color_bgr=(220, 235, 255), align="left", alpha=alpha, stroke_px=1)
    bx0, by_base, bar_w, gap, max_bh = px + int(48 * s), py + ph - int(10 * s), max(4, int(8 * s)), max(2, int(4 * s)), int(22 * s)
    vals = envelope[min(len(envelope) - 1, max(0, int(t * fps)))] if envelope is not None else [
        clamp01(0.25 + 0.55 * bp * (0.6 + 0.4 * math.sin(t * 9.0 + k * 0.7)) + 0.22 * abs(math.sin(t * 6.5 + k * 1.1))) for k in range(n_bars)
    ]
    for k, v in enumerate(vals):
        bh, x_b, u_c = max(3, int(max_bh * float(v))), bx0 + k * (bar_w + gap), k / max(1.0, float(n_bars - 1))
        col = (int(lerp(255, 195, u_c)), int(lerp(220, 100, u_c)), int(lerp(80, 255, u_c)))
        cv2.rectangle(img, (x_b, by_base - bh), (x_b + bar_w, by_base), col, -1)
        cv2.line(img, (x_b, by_base - bh), (x_b + bar_w, by_base - bh), (255, 255, 255), 1)


def draw_karaoke_captions(img, t, cues, y_ratio=0.77, accent_bgr=(75, 230, 255), hotbar_safe=True):
    active = next((c for c in cues if c[0] <= t <= c[1]), None)
    if active is None:
        return
    ts, te, text_or_words = active[0], active[1], active[2]
    hi_col = active[3] if len(active) > 3 else accent_bgr
    H, W = img.shape[:2]
    s = _ui_scale(W, H)
    vis, ent, ex, sc = window_spring(t, ts, te, 420.0, 18.0, 0.16)
    if not vis or sc <= 0.03:
        return
    if isinstance(text_or_words, str):
        rw = text_or_words.split()
        step = max(0.2, te - ts) / max(1, len(rw))
        word_spans = [(w, ts + i * step, ts + (i + 1) * step) for i, w in enumerate(rw)]
    else:
        word_spans = text_or_words

    fpx, gap = max(18, int(24 * s)), int(14 * s)
    layouts = []
    for w_txt, ws, we in word_spans:
        w_up = w_txt.upper()
        if ws <= t <= we:
            pop = clamp01(spring_eval(t - ws, 520.0, 15.0))
            w_fpx, col, glow, dy = int(fpx * lerp(1.0, 1.22, pop)), hi_col, hi_col, -int(3 * s * pop)
        elif t >= ws:
            w_fpx, col, glow, dy = fpx, (255, 255, 255), None, 0
        else:
            w_fpx, col, glow, dy = fpx, (165, 175, 195), None, 0
        ww, _ = measure_neo_text(w_up, w_fpx)
        layouts.append((w_up, w_fpx, ww, col, glow, dy))
    tot_w = sum(x[2] for x in layouts) + gap * max(0, len(layouts) - 1)
    cy = int(H * (0.76 if hotbar_safe else y_ratio))
    pw, ph = min(int(W * 0.92), tot_w + int(42 * s)), int(46 * s)
    draw_glass_panel(img, W // 2 - pw // 2, cy - ph // 2, pw, ph, radius=ph // 2, tint_bgr=(16, 14, 24),
                     bg_alpha=0.74, border_bgr=hi_col, accent_bgr=hi_col, blur_sigma=6.0, corner_brackets=False, alpha=ex * 0.92)
    x_cur = W // 2 - tot_w // 2
    for w_up, w_fpx, ww, col, glow, dy in layouts:
        draw_neo_text(img, w_up, (x_cur + ww // 2, cy + dy), font_px=w_fpx, color_bgr=col, alpha=ex, stroke_px=2, glow_bgr=glow)
        x_cur += ww + gap


def draw_poll_or_alert_card(img, t, t_start, t_end, question="WHO WINS THIS FIGHT?",
                            left_lbl="STEVE", right_lbl="LORD PIG", left_pct=0.52,
                            left_icon="steve_head", right_icon="pig_head",
                            left_bgr=(255, 210, 75), right_bgr=(180, 95, 255), pos="top_right"):
    vis, ent, ex, sc = window_spring(t, t_start, t_end, 310.0, 18.0, 0.25)
    if not vis or sc <= 0.03:
        return
    H, W = img.shape[:2]
    s, dt = _ui_scale(W, H), max(0.0, t - t_start)
    pw, ph, slide = int(285 * s), int(78 * s), 1.0 - clamp01(ent)
    px = (W - pw - int(20 * s) + int(slide * (pw + 50 * s))) if "right" in pos else (int(20 * s) - int(slide * (pw + 50 * s)))
    py = int(92 * s)
    draw_glass_panel(img, px, py, pw, ph, radius=int(12 * s), tint_bgr=(18, 18, 28), bg_alpha=0.82,
                     border_bgr=(90, 225, 255), accent_bgr=(90, 225, 255), blur_sigma=7.0, sheen_phase=dt * 1.1, corner_brackets=True, alpha=ex)
    draw_neo_text(img, question.upper(), (px + pw // 2, py + int(16 * s)), font_px=max(10, int(11 * s)), color_bgr=(230, 240, 255), alpha=ex, stroke_px=1)
    draw_pixel_icon(img, left_icon, px + int(22 * s), py + int(44 * s), target_px=int(22 * s), alpha=ex)
    draw_pixel_icon(img, right_icon, px + pw - int(22 * s), py + int(44 * s), target_px=int(22 * s), alpha=ex)
    bx0, bw_t, by_b, bh_b = px + int(42 * s), pw - int(84 * s), py + int(39 * s), max(8, int(10 * s))
    lp = lerp(0.5, left_pct, ease_out_expo(clamp01(dt / 0.55)))
    lw = max(4, int(bw_t * lp))
    cv2.rectangle(img, (bx0, by_b), (bx0 + lw, by_b + bh_b), left_bgr, -1)
    cv2.rectangle(img, (bx0 + lw, by_b), (bx0 + bw_t, by_b + bh_b), right_bgr, -1)
    cv2.line(img, (bx0 + lw, by_b - 2), (bx0 + lw, by_b + bh_b + 2), (255, 255, 255), 2)
    draw_neo_text(img, f"{left_lbl} {int(round(lp * 100))}%", (bx0, py + int(62 * s)), font_px=max(9, int(10 * s)), color_bgr=left_bgr, align="left", alpha=ex, stroke_px=1)
    draw_neo_text(img, f"{int(round((1.0 - lp) * 100))}% {right_lbl}", (bx0 + bw_t, py + int(62 * s)), font_px=max(9, int(10 * s)), color_bgr=right_bgr, align="right", alpha=ex, stroke_px=1)


def draw_voxel_confetti_and_hearts(img, t, t_start, origin_xy, count=26, mode="celebrate"):
    dt = t - t_start
    if dt < 0.0 or dt > 2.2 or origin_xy is None:
        return
    H, W = img.shape[:2]
    s, (ox, oy) = _ui_scale(W, H), origin_xy
    rng = np.random.default_rng(abs(int(t_start * 100)) + abs(int(ox)) + len(mode))
    fade = 1.0 - smoothstep(1.35, 2.2, dt)
    cols = [(80, 235, 255), (165, 85, 255), (110, 245, 135), (255, 215, 75), (255, 135, 235)]
    for k in range(count):
        ang, spd = float(rng.uniform(-math.pi * 0.92, -math.pi * 0.08)), float(rng.uniform(160.0, 440.0)) * s
        px, py = int(ox + math.cos(ang) * spd * dt), int(oy + math.sin(ang) * spd * dt + 0.5 * 420.0 * s * (dt ** 2))
        if -20 <= px < W + 20 and -20 <= py < H + 20:
            if mode == "love" or (mode == "celebrate" and k % 3 == 0):
                draw_pixel_icon(img, "heart_full", px, py, target_px=max(10, int(18 * s * (0.7 + 0.4 * fade))),
                                angle_deg=math.sin(dt * 8.0 + k) * 20.0, glow_bgr=(165, 85, 255), glow_alpha=0.35, alpha=fade)
            else:
                sz = max(3, int(6 * s))
                sx = max(2, int(sz * abs(math.cos(dt * 12.0 + k))))
                cv2.rectangle(img, (px - sx, py - sz), (px + sx, py + sz), cols[k % len(cols)], -1)
                cv2.rectangle(img, (px - sx, py - sz), (px + sx, py + sz), (255, 255, 255), 1)


def draw_outro_subscribe_cta(img, t, t_start, channel_name="STEVE & PIG",
                             sub_start=999997, sub_end=1000000, next_title="EP. 2: THE NETHER DATE"):
    dt = t - t_start
    if dt < 0.0:
        return
    H, W = img.shape[:2]
    s, sp, alpha = _ui_scale(W, H), spring_eval(dt, 280.0, 18.0), clamp01(dt / 0.25)
    draw_kinetic_hook_title(img, t, t_start, t_start + 30.0, ["THANKS", "FOR", "WATCHING!"],
                            subtitle="LIKE & SUBSCRIBE FOR MORE 3D SKITS", accent_bgr=(85, 235, 255), sub_bgr=(180, 110, 255), cy_ratio=0.17)

    cw, ch = int(min(W * 0.90, 620 * s)), int(124 * s)
    cx, cy = W // 2 - cw // 2, int(H * 0.72 + (1.0 - sp) * 80 * s)
    clicked_sub, clicked_bell = dt >= 1.55, dt >= 2.55
    bell_shake = math.sin((dt - 2.55) * 32.0) * math.exp(-(dt - 2.55) * 3.5) * 18.0 if clicked_bell else 0.0
    card_col = (110, 245, 145) if clicked_sub else (90, 225, 255)
    draw_glass_panel(img, cx, cy, cw, ch, radius=int(18 * s), tint_bgr=(18, 16, 26), bg_alpha=0.84,
                     border_bgr=card_col, accent_bgr=card_col, blur_sigma=10.0, sheen_phase=dt * 0.8, pulse_phase=t, corner_brackets=True, alpha=alpha)

    av_cx, av_cy = cx + int(54 * s), cy + ch // 2
    cv2.circle(img, (av_cx, av_cy), int(36 * s), (36, 32, 52), -1, cv2.LINE_AA)
    cv2.circle(img, (av_cx, av_cy), int(36 * s), (95, 235, 255), 2, cv2.LINE_AA)
    draw_pixel_icon(img, "steve_head", av_cx - int(10 * s), av_cy - int(4 * s), target_px=int(26 * s), alpha=alpha)
    draw_pixel_icon(img, "pig_head", av_cx + int(11 * s), av_cy + int(5 * s), target_px=int(24 * s), alpha=alpha)

    tx0 = cx + int(106 * s)
    draw_neo_text(img, channel_name, (tx0, cy + int(34 * s)), font_px=max(16, int(21 * s)), color_bgr=(255, 255, 255), align="left", alpha=alpha, stroke_px=1)
    cur_subs = int(round(lerp(sub_start, sub_end, smoothstep(1.55, 2.35, dt))))
    draw_neo_text(img, f"{cur_subs:,} SUBSCRIBERS", (tx0, cy + int(62 * s)), font_px=max(12, int(15 * s)),
                  color_bgr=(115, 255, 155) if clicked_sub else (195, 210, 235), align="left", alpha=alpha, stroke_px=1, glow_bgr=(90, 245, 130) if clicked_sub else None)
    draw_neo_text(img, f"UP NEXT: {next_title}", (tx0, cy + int(92 * s)), font_px=max(10, int(12 * s)), color_bgr=(255, 220, 95), align="left", alpha=alpha * 0.92, stroke_px=1)

    btn_press = 1.0 - 0.10 * math.exp(-((dt - 1.55) / 0.08) ** 2) if 1.48 <= dt <= 1.80 else 1.0
    btn_w, btn_h, btn_cx, btn_cy = int(170 * s * btn_press), int(48 * s * btn_press), cx + cw - int(154 * s), cy + ch // 2
    draw_glass_panel(img, btn_cx - btn_w // 2, btn_cy - btn_h // 2, btn_w, btn_h, radius=btn_h // 2,
                     tint_bgr=(72, 200, 95) if clicked_sub else (52, 48, 235), bg_alpha=0.92, border_bgr=(255, 255, 255),
                     accent_bgr=(255, 255, 255), blur_sigma=0.0, sheen_phase=(dt - 1.55) * 1.8 if clicked_sub else None, corner_brackets=False, alpha=alpha)
    draw_neo_text(img, "SUBSCRIBED!" if clicked_sub else "SUBSCRIBE", (btn_cx, btn_cy), font_px=max(13, int(16 * s * btn_press)), color_bgr=(255, 255, 255), alpha=alpha, stroke_px=1)

    if 1.55 <= dt <= 2.35:
        u_sw = (dt - 1.55) / 0.80
        _blend_roi_circle(img, btn_cx, btn_cy, int(lerp(20, 120, ease_out_expo(u_sw)) * s), (120, 255, 160), max(1, int((1.0 - u_sw) * 5 * s)), (1.0 - u_sw) * 0.65)
        draw_voxel_confetti_and_hearts(img, t, t_start + 1.55, (btn_cx, btn_cy), count=18, mode="celebrate")

    bell_cx, bell_cy = cx + cw - int(42 * s), btn_cy
    cv2.circle(img, (bell_cx, bell_cy), int(23 * s), (55, 95, 70) if clicked_bell else (42, 46, 62), -1, cv2.LINE_AA)
    cv2.circle(img, (bell_cx, bell_cy), int(23 * s), (255, 225, 85) if clicked_bell else (130, 140, 165), 2, cv2.LINE_AA)
    draw_pixel_icon(img, "bell", bell_cx, bell_cy, target_px=int(24 * s), angle_deg=bell_shake, glow_bgr=(70, 225, 255) if clicked_bell else None, glow_alpha=0.55, alpha=alpha)
    if 2.55 <= dt <= 3.35:
        u_b = (dt - 2.55) / 0.80
        _blend_roi_circle(img, bell_cx, bell_cy, int(lerp(18, 65, ease_out_expo(u_b)) * s), (70, 225, 255), max(1, int((1.0 - u_b) * 4 * s)), (1.0 - u_b) * 0.7)

    if 0.45 <= dt <= 3.80:
        p_start, p_sub, p_bell, p_exit = (btn_cx + int(140 * s), cy + int(180 * s)), (btn_cx + int(10 * s), btn_cy + int(8 * s)), (bell_cx + int(8 * s), bell_cy + int(8 * s)), (bell_cx + int(90 * s), cy + int(150 * s))
        if dt < 1.45:
            cur_xy = cubic_bezier(p_start, (p_start[0], p_sub[1] + 50 * s), (p_sub[0] + 40 * s, p_sub[1] + 35 * s), p_sub, smoothstep(0.45, 1.45, dt))
        elif dt < 1.85:
            cur_xy = p_sub
        elif dt < 2.48:
            cur_xy = cubic_bezier(p_sub, (p_sub[0] + 30 * s, p_sub[1] - 30 * s), (p_bell[0] - 25 * s, p_bell[1] - 25 * s), p_bell, smoothstep(1.85, 2.48, dt))
        elif dt < 2.85:
            cur_xy = p_bell
        else:
            u = smoothstep(2.85, 3.80, dt)
            cur_xy = lerp(p_bell[0], p_exit[0], u), lerp(p_bell[1], p_exit[1], u)
        draw_pixel_icon(img, "cursor", int(cur_xy[0]), int(cur_xy[1]),
                        target_px=int(30 * s * (0.82 if (1.48 <= dt <= 1.68 or 2.48 <= dt <= 2.68) else 1.0)),
                        glow_bgr=(255, 255, 255), glow_alpha=0.25, alpha=1.0 - smoothstep(3.30, 3.80, dt))


def draw_shorts_safe_guides(img):
    """Translucent 9:16 YouTube Shorts / Reels safe-zone preview overlay for vertical exports."""
    H, W = img.shape[:2]
    ov = img.copy()
    cv2.rectangle(ov, (0, int(H * 0.78)), (W, H), (20, 20, 180), -1)
    cv2.rectangle(ov, (int(W * 0.84), int(H * 0.42)), (W, int(H * 0.78)), (20, 20, 180), -1)
    cv2.rectangle(ov, (0, 0), (W, int(H * 0.10)), (20, 20, 180), -1)
    img[:] = cv2.addWeighted(ov, 0.22, img, 0.78, 0.0)
    draw_neo_text(img, "SHORTS UI SAFE ZONE", (W // 2, int(H * 0.82)), font_px=14, color_bgr=(180, 210, 255))

