import os
import sys
import math
import glob
import wave
import time
import shutil
import argparse
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ==============================================================================
# 1. EASING LIBRARY & CONFIG
# ==============================================================================
SR = 44100

def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))

def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3

def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 4 * t * t * t if t < 0.5 else 1.0 - ((-2 * t + 2) ** 3) / 2.0

def ease_out_expo(t: float) -> float:
    t = clamp01(t)
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))

def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)

# ==============================================================================
# 2. CROSS-PLATFORM FONT LOADER
# ==============================================================================
def find_font(mono: bool = False, bold: bool = True):
    candidates = (
        ["LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc"]
        if mono else
        (["LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf", "arialbd.ttf", "Helvetica.ttc"]
         if bold else
         ["LiberationSans-Regular.ttf", "DejaVuSans.ttf", "segoeui.ttf", "arial.ttf", "Helvetica.ttc"])
    )
    search_dirs = ["/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts", "/System/Library/Fonts", "/Library/Fonts"]
    for name in candidates:
        for base in search_dirs:
            if os.path.exists(base):
                matches = glob.glob(os.path.join(base, "**", name), recursive=True)
                if matches:
                    return matches[0]
    return None

FONT_BOLD_PATH = find_font(mono=False, bold=True)
FONT_REG_PATH = find_font(mono=False, bold=False)
FONT_MONO_PATH = find_font(mono=True, bold=True)
_FONT_CACHE = {}

def get_font(size: int, style: str = "bold"):
    size = max(8, int(size))
    key = (size, style)
    if key not in _FONT_CACHE:
        path = {"bold": FONT_BOLD_PATH, "reg": FONT_REG_PATH, "mono": FONT_MONO_PATH}.get(style, FONT_BOLD_PATH)
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
        except Exception:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]

# ==============================================================================
# 3. PROCEDURAL SFX ENGINE (10 SYNTHESIZED SOUND PRIMITIVES)
# ==============================================================================
class ProceduralSFX:
    def __init__(self, duration_sec: float, sr: int = SR):
        self.sr = sr
        self.n_samples = int(duration_sec * sr) + sr
        self.buf = np.zeros((self.n_samples, 2), dtype=np.float32)

    def _mix(self, t_sec: float, sig: np.ndarray, gain: float = 0.5):
        idx = int(t_sec * self.sr)
        if idx >= self.n_samples or idx < 0:
            return
        stereo = np.stack([sig, sig], axis=1) if sig.ndim == 1 else sig
        end = min(self.n_samples, idx + len(stereo))
        length = end - idx
        if length > 0:
            self.buf[idx:end] += stereo[:length] * gain

    def add_whoosh(self, t_sec: float, dur: float = 0.35, gain: float = 0.35):
        n = int(dur * self.sr)
        noise = np.random.default_rng(int(t_sec * 1000) + 1).normal(0, 1, n).astype(np.float32)
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.6
        shaped = np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same")
        tone = 0.18 * np.sin(2 * np.pi * np.cumsum(np.linspace(180, 620, n)) / self.sr)
        self._mix(t_sec, ((shaped * 1.4 + tone) * env).astype(np.float32), gain)

    def add_pop(self, t_sec: float, pitch_start: float = 650.0, gain: float = 0.35):
        dur = 0.08
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        freq = pitch_start * np.exp(-tt * 28.0) + 120.0
        env = np.exp(-tt * 42.0) * np.minimum(1.0, tt / 0.004)
        self._mix(t_sec, (np.sin(2 * np.pi * np.cumsum(freq) / self.sr) * env).astype(np.float32), gain)

    def add_chime(self, t_sec: float, gain: float = 0.25):
        dur = 0.35
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        sig = (np.sin(2 * np.pi * 1046.5 * tt) + 0.5 * np.sin(2 * np.pi * 1567.98 * tt)) * np.exp(-tt * 9.0)
        self._mix(t_sec, sig.astype(np.float32), gain)

    def add_thump(self, t_sec: float, gain: float = 0.55):
        dur = 0.32
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        freq = 95.0 * np.exp(-tt * 14.0) + 34.0
        env = np.exp(-tt * 9.5) * np.minimum(1.0, tt / 0.005)
        self._mix(t_sec, (np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(freq) / self.sr)) * env).astype(np.float32), gain)

    def add_tick(self, t_sec: float, gain: float = 0.16):
        dur = 0.025
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        click = np.random.default_rng(int(t_sec * 10000) + 7).normal(0, 1, n) * 0.4 + np.sin(2 * np.pi * 2400 * tt)
        self._mix(t_sec, (click * np.exp(-tt * 160.0)).astype(np.float32), gain)

    def add_riser(self, t_sec: float, dur: float = 0.55, gain: float = 0.25):
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        phase = 2 * np.pi * np.cumsum(110.0 * (2.0 ** (tt / dur * 2.2))) / self.sr
        env = (tt / dur) ** 2.0 * np.minimum(1.0, (dur - tt) / 0.03)
        self._mix(t_sec, ((np.sin(phase) + 0.3 * np.sin(2 * phase)) * env).astype(np.float32), gain)

    def add_beep(self, t_sec: float, freq: float = 1320.0, dur: float = 0.07, gain: float = 0.20):
        n = int(dur * self.sr)
        tt = np.linspace(0, dur, n)
        env = np.minimum(1.0, tt / 0.004) * np.exp(-tt * 28.0)
        self._mix(t_sec, (np.sin(2 * np.pi * freq * tt) * env).astype(np.float32), gain)

    def add_static_burst(self, t_sec: float, dur: float = 0.18, gain: float = 0.22):
        n = int(dur * self.sr)
        noise = np.random.default_rng(int(t_sec * 500) + 3).normal(0, 1, n).astype(np.float32)
        env = np.sin(np.linspace(0, np.pi, n))
        self._mix(t_sec, (noise * env).astype(np.float32), gain)

    def add_shutter_slam(self, t_sec: float, gain: float = 0.45):
        self.add_thump(t_sec, gain=gain)
        self.add_tick(t_sec + 0.01, gain=gain * 0.6)

    def get_energy(self, t_sec: float, n_bars: int = 12) -> np.ndarray:
        idx = int(t_sec * self.sr)
        win = int(0.03 * self.sr)
        seg = self.buf[max(0, idx - win):min(self.n_samples, idx + win), 0]
        if len(seg) < 16:
            return np.zeros(n_bars, dtype=np.float32)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        return np.array([
            min(1.0, rms * 3.8 * (0.55 + 0.45 * math.sin(t_sec * (8.0 + i * 1.7) + i)) + 0.08)
            for i in range(n_bars)
        ], dtype=np.float32)

    def save_wav(self, path: str, total_dur: float):
        n = min(self.n_samples, int(total_dur * self.sr))
        pcm = (np.tanh(self.buf[:n]) * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())

# ==============================================================================
# 4. VIDEO SOURCE (PURE BLACK, DARK STUDIO GRID, OR REAL VIDEO)
# ==============================================================================
class FrameSource:
    def __init__(self, w: int, h: int, bg_mode: str = "grid", input_video: str | None = None):
        self.w, self.h = w, h
        self.bg_mode = bg_mode
        self.cap = None
        if input_video:
            self.cap = cv2.VideoCapture(input_video)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open input video: {input_video}")
        self.templates = self._build_templates()

    def _build_templates(self):
        bases = []
        for v in range(3):
            if self.bg_mode == "black":
                bases.append(np.zeros((self.h, self.w, 3), dtype=np.uint8))
                continue
            f = np.full((self.h, self.w, 3), (7, 9, 13), dtype=np.uint8)
            for x in range(0, self.w, 80):
                cv2.line(f, (x, 0), (x, self.h), (15, 18, 24), 1)
            for y in range(0, self.h, 80):
                cv2.line(f, (0, y), (self.w, y), (15, 18, 24), 1)
            if v == 0:
                cv2.circle(f, (self.w // 2, self.h // 2), 210, (18, 24, 34), 2, cv2.LINE_AA)
                cv2.circle(f, (self.w // 2, self.h // 2), 140, (22, 30, 44), 1, cv2.LINE_AA)
            elif v == 1:
                cv2.rectangle(f, (self.w // 2 - 260, self.h // 2 - 150), (self.w // 2 + 260, self.h // 2 + 150), (20, 25, 36), 2)
            elif v == 2:
                ov = f.copy()
                cv2.circle(ov, (self.w // 2 + 120, self.h // 2), 240, (15, 52, 75), -1)
                cv2.circle(ov, (self.w // 2 - 180, self.h // 2 + 60), 180, (68, 20, 55), -1)
                f = cv2.addWeighted(f, 0.45, cv2.GaussianBlur(ov, (0, 0), 65), 0.55, 0)
            bases.append(f)
        return bases

    def get(self, variant: int = 0) -> np.ndarray:
        if self.cap is not None:
            ok, bgr = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self.cap.read()
            if ok:
                return cv2.cvtColor(cv2.resize(bgr, (self.w, self.h)), cv2.COLOR_BGR2RGB)
        return self.templates[variant % len(self.templates)].copy()

# ==============================================================================
# 5. CAMERA, OPTICAL, COLOR & TRANSITION PRIMITIVES
# ==============================================================================
def fx_zoom_pan(frame, zoom=1.0, dx=0.0, dy=0.0, angle_deg=0.0):
    h, w = frame.shape[:2]
    if abs(zoom - 1.0) < 1e-4 and abs(dx) < 1e-2 and abs(dy) < 1e-2 and abs(angle_deg) < 1e-3:
        return frame
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, zoom)
    M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

def fx_punch_zoom(frame, t_since, peak=0.18, dur=0.45):
    if t_since < 0 or t_since > dur:
        return frame
    p = t_since / dur
    z = 1.0 + peak * (ease_out_cubic(p / 0.15) if p < 0.15 else (1.0 - ease_out_cubic((p - 0.15) / 0.85)))
    return fx_zoom_pan(frame, zoom=z)

def fx_camera_shake(frame, t_since, amp=16.0, dur=0.4):
    if t_since < 0 or t_since > dur:
        return frame
    d = math.exp(-t_since * 9.0)
    return fx_zoom_pan(frame, 1.03, amp * d * math.sin(t_since * 58.0), amp * 0.7 * d * math.cos(t_since * 71.0), 1.1 * d * math.sin(t_since * 47.0))

def fx_perspective_tilt(frame, yaw_deg=12.0, pitch_deg=4.0):
    h, w = frame.shape[:2]
    dx = math.sin(math.radians(yaw_deg)) * w * 0.08
    dy = math.sin(math.radians(pitch_deg)) * h * 0.08
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [max(0, dx), max(0, dy)],
        [w - max(0, -dx), max(0, -dy) + abs(dx) * 0.25],
        [w - max(0, -dx), h - max(0, dy) - abs(dx) * 0.25],
        [max(0, dx), h - max(0, -dy)],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(5, 6, 10))

def fx_letterbox(frame, amount, max_bar=72):
    h, w = frame.shape[:2]
    b = int(max_bar * clamp01(amount))
    if b <= 0:
        return frame
    out = frame.copy(); out[:b, :] = 4; out[h - b:, :] = 4
    cv2.line(out, (0, b), (w, b), (55, 55, 65), 1); cv2.line(out, (0, h - b), (w, h - b), (55, 55, 65), 1)
    return out

def fx_chromatic_aberration(frame, shift_px=5):
    if shift_px <= 0:
        return frame
    r, g, b = cv2.split(frame)
    return cv2.merge([np.roll(r, shift_px, axis=1), g, np.roll(b, -shift_px, axis=1)])

def fx_scanlines(frame, strength=0.18):
    out = frame.copy()
    out[::3, :, :] = (out[::3, :, :].astype(np.float32) * (1.0 - strength)).astype(np.uint8)
    return out

def fx_mosaic_censor(frame, x, y, w_box, h_box, block=16):
    out = frame.copy()
    roi = out[y:y + h_box, x:x + w_box]
    small = cv2.resize(roi, (max(1, w_box // block), max(1, h_box // block)), interpolation=cv2.INTER_LINEAR)
    out[y:y + h_box, x:x + w_box] = cv2.resize(small, (w_box, h_box), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(out, (x, y), (x + w_box, y + h_box), (255, 80, 90), 2)
    return out

def fx_tilt_shift(frame, focus_y_ratio=0.5, band_ratio=0.26):
    h = frame.shape[0]
    blurred = cv2.GaussianBlur(frame, (25, 25), 0)
    cy = int(h * focus_y_ratio)
    half = int(h * band_ratio * 0.5)
    y_idx = np.arange(h, dtype=np.float32)[:, None, None]
    dist = np.maximum(0.0, np.abs(y_idx - cy) - half)
    alpha = np.clip(dist / (h * 0.18), 0.0, 1.0)
    return (frame.astype(np.float32) * (1.0 - alpha) + blurred.astype(np.float32) * alpha).astype(np.uint8)

def fx_vhs_tape(frame, t_sec):
    h, w = frame.shape[:2]
    out = fx_chromatic_aberration(frame, 3)
    band_y = int((t_sec * 160) % (h - 40))
    rng = np.random.default_rng(int(t_sec * 30) + 13)
    noise = rng.integers(0, 95, (28, w, 1), dtype=np.uint8)
    out[band_y:band_y + 28] = np.clip(out[band_y:band_y + 28].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for dy in range(0, 28, 3):
        out[band_y + dy] = np.roll(out[band_y + dy], int(rng.integers(-18, 18)), axis=0)
    return fx_scanlines(out, 0.22)

def fx_cctv_nightvision(frame, t_sec):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    nv = np.zeros_like(frame)
    nv[:, :, 0] = (gray * 0.18).astype(np.uint8)
    nv[:, :, 1] = np.clip(gray * 1.15 + 22, 0, 255).astype(np.uint8)
    nv[:, :, 2] = (gray * 0.35).astype(np.uint8)
    cx, cy = w // 2, h // 2
    cv2.line(nv, (cx - 45, cy), (cx + 45, cy), (110, 255, 160), 1)
    cv2.line(nv, (cx, cy - 45), (cx, cy + 45), (110, 255, 160), 1)
    cv2.circle(nv, (cx, cy), 85, (90, 230, 140), 1, cv2.LINE_AA)
    return fx_scanlines(nv, 0.25)

def fx_anime_speed_lines(frame, t_sec, color=(130, 235, 255)):
    h, w = frame.shape[:2]
    out = frame.copy()
    cx, cy = w // 2, h // 2
    rng = np.random.default_rng(int(t_sec * 18) + 77)
    for _ in range(42):
        ang = rng.uniform(0, 2 * math.pi)
        r1 = rng.uniform(260, 400)
        r2 = r1 + rng.uniform(180, 360)
        p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
        p2 = (int(cx + math.cos(ang) * r2), int(cy + math.sin(ang) * r2))
        cv2.line(out, p1, p2, color, int(rng.integers(1, 4)), cv2.LINE_AA)
    return out

def fx_edge_pulse(frame, t_sec, color=(255, 65, 85), speed=6.0):
    h, w = frame.shape[:2]
    amp = 0.5 + 0.5 * math.sin(t_sec * speed)
    thickness = int(6 + 10 * amp)
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), tuple(int(c * (0.4 + 0.6 * amp)) for c in color), thickness)
    return out

class PolishCache:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        yg, xg = np.ogrid[:h, :w]
        self.yg, self.xg = yg, xg
        self.dist = np.sqrt((xg - w / 2.0) ** 2 + (yg - h / 2.0) ** 2)
        self.angle = np.arctan2(yg - h / 2.0, xg - w / 2.0)
        spot_dist = np.sqrt((xg - 410) ** 2 + (yg - 380) ** 2)
        self.spot_u16 = ((0.35 + 0.65 * np.clip((115 + 45 - spot_dist) / 45.0, 0.0, 1.0)) * 256.0).astype(np.uint16)[:, :, None]
        yn, xn = np.ogrid[-1:1:h*1j, -1:1:w*1j]
        self.vignette_u16 = (np.clip(1.0 - 0.38 * (xn**2 + yn**2), 0.45, 1.0) * 256.0).astype(np.uint16)[:, :, None]
        rng = np.random.default_rng(99)
        self.motes = np.column_stack([rng.uniform(0, w, 28), rng.uniform(0, h, 28), rng.uniform(12, 34, 28), rng.uniform(1.2, 2.8, 28), rng.uniform(0.25, 0.65, 28)])
        small_n = rng.uniform(0, 1, (h // 16, w // 16)).astype(np.float32)
        self.luma_noise = cv2.resize(small_n, (w, h), interpolation=cv2.INTER_CUBIC)

    def spotlight(self, frame, pulse=0.0):
        out = ((frame.astype(np.uint16) * self.spot_u16) >> 8).astype(np.uint8)
        cv2.circle(out, (410, 380), int(115 + 6 * math.sin(pulse * 6.0)), (60, 210, 255), 2, cv2.LINE_AA)
        return out

    def film_polish(self, frame, t):
        out = ((frame.astype(np.uint16) * self.vignette_u16) >> 8).astype(np.uint8)
        for mx, my, spd, rad, alp in self.motes:
            x = int((mx + math.sin(t * 0.7 + my * 0.01) * 18) % self.w)
            y = int((my - t * spd) % self.h)
            c = int(120 * alp)
            cv2.circle(out, (x, y), int(rad), (c, c + 15, c + 30), -1, cv2.LINE_AA)
        return out

# ==============================================================================
# 6. 11 TRANSITION PRIMITIVES (CLIP A -> CLIP B)
# ==============================================================================
def trans_whip_pan(fa, fb, p):
    h, w = fa.shape[:2]
    shift = int(ease_in_out_cubic(p) * w); canvas = np.zeros_like(fa)
    if shift < w: canvas[:, :w - shift] = fa[:, shift:]
    if shift > 0: canvas[:, w - shift:] = fb[:, :shift]
    blur_amt = int(math.sin(clamp01(p) * math.pi) * 45)
    if blur_amt >= 3: canvas = cv2.filter2D(canvas, -1, np.ones((1, blur_amt), dtype=np.float32) / blur_amt)
    return canvas

def trans_zoom_through(fa, fb, p):
    if p < 0.5:
        q = p / 0.5; k = int(1 + 24 * q) | 1
        return cv2.GaussianBlur(fx_zoom_pan(fa, zoom=1.0 + 1.4 * (q ** 2)), (k, k), 0)
    q = (p - 0.5) / 0.5; k = int(1 + 24 * (1.0 - q)) | 1
    return cv2.GaussianBlur(fx_zoom_pan(fb, zoom=0.55 + 0.45 * ease_out_cubic(q)), (k, k), 0)

def trans_flash_cut(fa, fb, p):
    base = fa if p < 0.5 else fb; flash = (math.sin(clamp01(p) * math.pi) ** 2.2) * 0.92
    return cv2.addWeighted(base, 1.0 - flash, np.full_like(base, 255), flash, 0)

def trans_angled_wipe(fa, fb, p, cache: PolishCache):
    h, w = fa.shape[:2]
    line_x = ease_in_out_cubic(p) * (w + 300) - 150 + (cache.yg / h) * 260
    mask = (cache.xg < line_x).astype(np.uint8)[:, :, None]
    out = fb * mask + fa * (1 - mask); out[np.abs(cache.xg - line_x) < 4] = (70, 225, 255)
    return out

def trans_glitch_cut(fa, fb, p):
    h = fa.shape[0]; base = (fa if p < 0.5 else fb).copy(); intensity = math.sin(clamp01(p) * math.pi)
    if intensity < 0.05: return base
    rng = np.random.default_rng(int(p * 1000) + 5)
    for _ in range(int(8 + 14 * intensity)):
        y0 = int(rng.integers(0, h - 30)); h0 = int(rng.integers(6, 36)); dx = int(rng.integers(-65, 65) * intensity)
        base[y0:y0 + h0] = np.roll(base[y0:y0 + h0], dx, axis=1)
    s = int(22 * intensity); r, g, b = cv2.split(base)
    return cv2.merge([np.roll(r, s, axis=1), g, np.roll(b, -s, axis=1)])

def trans_iris_wipe(fa, fb, p, cache: PolishCache):
    max_r = math.hypot(cache.w / 2, cache.h / 2)
    r = ease_in_out_cubic(p) * max_r
    mask = (cache.dist < r).astype(np.uint8)[:, :, None]
    out = fb * mask + fa * (1 - mask)
    out[np.abs(cache.dist - r) < 4] = (255, 210, 65)
    return out

def trans_blinds_wipe(fa, fb, p, cache: PolishCache, slats=10):
    slat_w = cache.w / slats
    local_x = (cache.xg % slat_w) / slat_w
    mask = (local_x < ease_in_out_cubic(p)).astype(np.uint8)[:, :, None]
    return fb * mask + fa * (1 - mask)

def trans_radial_sweep(fa, fb, p, cache: PolishCache):
    ang = (cache.angle + math.pi) / (2 * math.pi)
    e = ease_in_out_cubic(p)
    mask = (ang < e).astype(np.uint8)[:, :, None]
    out = fb * mask + fa * (1 - mask)
    out[np.abs(ang - e) < 0.006] = (90, 235, 255)
    return out

def trans_luma_dissolve(fa, fb, p, cache: PolishCache):
    thresh = ease_in_out_cubic(p)
    mask = (cache.luma_noise < thresh).astype(np.uint8)[:, :, None]
    out = fb * mask + fa * (1 - mask)
    out[np.abs(cache.luma_noise - thresh) < 0.03] = (255, 165, 60)
    return out

def trans_film_roll(fa, fb, p):
    h, w = fa.shape[:2]
    shift = int(ease_in_out_cubic(p) * h)
    canvas = np.zeros_like(fa)
    if shift < h: canvas[:h - shift, :] = fa[shift:, :]
    if shift > 0: canvas[h - shift:, :] = fb[:shift, :]
    bar_y = h - shift
    if 6 <= bar_y < h - 6:
        canvas[bar_y - 6:bar_y + 6, :] = (25, 28, 35)
        for sx in range(40, w, 80):
            canvas[bar_y - 4:bar_y + 4, sx:sx + 24] = (230, 235, 245)
    return canvas

def trans_pixel_dissolve(fa, fb, p):
    h, w = fa.shape[:2]
    base = fa if p < 0.5 else fb
    blk = max(1, int(1 + 48 * math.sin(clamp01(p) * math.pi)))
    if blk <= 2: return base
    small = cv2.resize(base, (max(1, w // blk), max(1, h // blk)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

def pil_paste_overlay(frame_rgb, layer_rgba):
    bg = Image.fromarray(frame_rgb); bg.paste(layer_rgba, (0, 0), layer_rgba); return np.asarray(bg)

# ==============================================================================
# 7. ALL TEXT, DATA, MAP, SOCIAL & UI OVERLAY WIDGETS
# ==============================================================================
def draw_slam_text(draw, w, h, text, p, subtext=""):
    e = ease_out_expo(min(1.0, p * 2.2)); scale = 2.3 - 1.3 * e; alpha = int(255 * clamp01(p * 4.0))
    font = get_font(int(76 * scale), "bold"); bb = draw.textbbox((0, 0), text, font=font)
    tx, ty = (w - (bb[2] - bb[0])) // 2, (h - (bb[3] - bb[1])) // 2 - 40
    draw.text((tx + 4, ty + 6), text, font=font, fill=(0, 0, 0, int(alpha * 0.7)))
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, alpha))
    if subtext and p > 0.25:
        sp = ease_out_cubic((p - 0.25) / 0.35); f_sub = get_font(26, "reg"); sb = draw.textbbox((0, 0), subtext, font=f_sub)
        sy = int(h // 2 + 34 + (1.0 - sp) * 20)
        draw.text(((w - (sb[2] - sb[0])) // 2, sy), subtext, font=f_sub, fill=(110, 235, 255, int(255 * sp)))

def draw_masked_slide_text(draw, w, h, title, subtitle, p):
    e = ease_out_cubic(min(1.0, p * 2.0)); e2 = ease_out_cubic(clamp01((p - 0.15) * 2.2)); cy = h // 2; lw = int(520 * e)
    f1 = get_font(56, "bold"); b1 = draw.textbbox((0, 0), title, font=f1)
    y1 = int(cy - (b1[3] - b1[1]) - 24 + (1.0 - e) * 70)
    if y1 < cy - 4:
        draw.text(((w - (b1[2] - b1[0])) // 2, y1), title, font=f1, fill=(255, 255, 255, 255))
        draw.rectangle([0, cy - 2, w, cy + 120], fill=(0, 0, 0, 0))
    draw.rectangle([w // 2 - lw // 2, cy - 2, w // 2 + lw // 2, cy + 2], fill=(60, 220, 255, 230))
    f2 = get_font(28, "reg"); b2 = draw.textbbox((0, 0), subtitle, font=f2); y2 = int(cy + 16 - (1.0 - e2) * 50)
    if y2 > cy - 10:
        draw.text(((w - (b2[2] - b2[0])) // 2, max(cy + 8, y2)), subtitle, font=f2, fill=(190, 205, 225, int(255 * e2)))

def draw_karaoke_captions(draw, w, h, words, active_idx, word_p):
    gap = 22; widths = []
    for i, word in enumerate(words):
        sc = 1.0 + 0.16 * ease_out_back(min(1.0, word_p * 2.5)) if i == active_idx else 1.0
        f = get_font(int(44 * sc), "bold"); bb = draw.textbbox((0, 0), word, font=f); widths.append((bb[2] - bb[0], bb[3] - bb[1], f))
    x = (w - (sum(z[0] for z in widths) + gap * (len(words) - 1))) // 2; y_base = int(h * 0.56)
    for i, word in enumerate(words):
        tw, th, f = widths[i]; y = y_base - th // 2
        if i == active_idx:
            draw.rounded_rectangle([x - 14, y - 10, x + tw + 14, y + th + 16], radius=12, fill=(255, 195, 30, 245))
            draw.text((x, y), word, font=f, fill=(15, 15, 20, 255))
        else:
            draw.text((x, y), word, font=f, fill=(255, 255, 255, 235) if i < active_idx else (130, 140, 160, 200))
        x += tw + gap

def draw_highlighter_phrase(draw, w, prefix, highlight, p):
    e = ease_out_cubic(clamp01((p - 0.15) * 2.2)); f = get_font(42, "bold")
    b_full = draw.textbbox((0, 0), prefix + highlight, font=f); b_pre = draw.textbbox((0, 0), prefix, font=f); b_hi = draw.textbbox((0, 0), highlight, font=f)
    x0, y0 = (w - (b_full[2] - b_full[0])) // 2, 330
    hx0 = x0 + (b_pre[2] - b_pre[0]) - 6; hw = int(((b_hi[2] - b_hi[0]) + 16) * e); hh = (b_hi[3] - b_hi[1]) + 18
    if hw > 2: draw.rounded_rectangle([hx0, y0 - 2, hx0 + hw, y0 + hh], radius=6, fill=(255, 220, 40, 215))
    draw.text((x0, y0), prefix, font=f, fill=(240, 245, 255, 255))
    draw.text((x0 + (b_pre[2] - b_pre[0]), y0), highlight, font=f, fill=(20, 22, 28, 255) if e > 0.4 else (240, 245, 255, 255))

def draw_typewriter(draw, w, text, p, t_sec):
    n_chars = int(clamp01(p * 1.45) * len(text))
    display = f"> {text[:n_chars]}{'_' if int(t_sec * 4) % 2 == 0 else ' '}"
    draw.rounded_rectangle([110, 215, w - 110, 320], radius=14, fill=(16, 22, 32, 225), outline=(65, 235, 165, 185), width=2)
    draw.text((145, 248), display, font=get_font(29, "mono"), fill=(85, 245, 175, 255))

def draw_scramble_decode(draw, w, target, p):
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#$%&*"
    locked = int(clamp01(p * 1.35) * len(target)); rng = np.random.default_rng(int(p * 45) + 11)
    out_str = "".join(ch if (ch == " " or i < locked) else chars[int(rng.integers(0, len(chars)))] for i, ch in enumerate(target))
    f = get_font(44, "mono"); bb = draw.textbbox((0, 0), out_str, font=f)
    draw.text(((w - (bb[2] - bb[0])) // 2, 415), out_str, font=f, fill=(240, 245, 255, 255))

def draw_3d_block_text(draw, w, text, p):
    e = ease_out_back(clamp01(p * 2.0))
    f = get_font(78, "bold"); bb = draw.textbbox((0, 0), text, font=f)
    tx, ty = (w - (bb[2] - bb[0])) // 2, int(230 + (1.0 - e) * 40)
    depth = int(12 * e)
    for d in range(depth, 0, -1):
        draw.text((tx + d, ty + d), text, font=f, fill=(25, 110, 155, 255))
    draw.text((tx, ty), text, font=f, fill=(255, 255, 255, 255))

def draw_neon_flicker(layer, w, text, p, t_sec):
    flicker = 1.0 if p > 0.35 else (1.0 if math.sin(t_sec * 48.0) > -0.2 else 0.25)
    a = int(255 * flicker)
    glow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    f = get_font(62, "bold"); bb = gd.textbbox((0, 0), text, font=f)
    tx, ty = (w - (bb[2] - bb[0])) // 2, 410
    gd.text((tx, ty), text, font=f, fill=(0, 235, 255, int(210 * flicker)))
    glow = glow.filter(ImageFilter.GaussianBlur(10))
    layer.alpha_composite(glow)
    d = ImageDraw.Draw(layer)
    d.text((tx, ty), text, font=f, fill=(220, 255, 255, a))

def draw_verified_stamp(draw, w, h, label, p):
    e = ease_out_expo(clamp01(p * 2.5)); sc = 2.6 - 1.6 * e
    f = get_font(int(58 * sc), "bold"); bb = draw.textbbox((0, 0), label, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    stamp_img = Image.new("RGBA", (tw + 60, th + 40), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp_img)
    sd.rounded_rectangle([4, 4, tw + 54, th + 34], radius=10, outline=(255, 70, 85, 235), width=6)
    sd.text((30, 16), label, font=f, fill=(255, 70, 85, 235))
    rot = stamp_img.rotate(14, expand=True, resample=Image.Resampling.BICUBIC)
    draw._image.alpha_composite(rot, ((w - rot.width) // 2, (h - rot.height) // 2))

def draw_odometer_counter(draw, w, target_dollars, p):
    val = int(target_dollars * ease_out_cubic(clamp01(p * 1.35))); s_val = f"${val:,}"
    draw.rounded_rectangle([w // 2 - 260, 235, w // 2 + 260, 355], radius=18, fill=(16, 24, 36, 230), outline=(80, 240, 175, 190), width=2)
    f = get_font(68, "mono"); bb = draw.textbbox((0, 0), s_val, font=f)
    draw.text(((w - (bb[2] - bb[0])) // 2, 256), s_val, font=f, fill=(85, 245, 175, 255))
    draw.text((w // 2 - 140, 200), "REVENUE ODOMETER ROLL", font=get_font(18, "bold"), fill=(160, 200, 235, 230))

def draw_source_citation(draw, w, h, citation, p):
    e = ease_out_cubic(clamp01(p * 3.0))
    f = get_font(15, "mono"); bb = draw.textbbox((0, 0), citation, font=f); tw = bb[2] - bb[0]
    x = int(w - tw - 48 + (1.0 - e) * 180); y = 112
    draw.rounded_rectangle([x - 14, y - 6, x + tw + 14, y + 24], radius=6, fill=(18, 22, 32, 220), outline=(120, 150, 190, 140), width=1)
    draw.text((x, y), citation, font=f, fill=(210, 225, 245, 240))

def draw_news_ticker(draw, w, h, text, t_sec):
    y0 = h - 98
    draw.rectangle([0, y0, w, y0 + 40], fill=(18, 22, 30, 235))
    draw.rectangle([0, y0, 165, y0 + 40], fill=(235, 45, 65, 255))
    draw.text((20, y0 + 9), "LIVE ALERT", font=get_font(20, "bold"), fill=(255, 255, 255, 255))
    scroll_x = int(w - ((t_sec * 210) % (w + 900)))
    draw.text((max(180, scroll_x), y0 + 10), text, font=get_font(19, "mono"), fill=(240, 245, 255, 240))

def draw_callout_pointer(draw, tx, ty, label, sub, p):
    e1, e2, e3 = ease_out_cubic(clamp01(p * 3.0)), ease_out_cubic(clamp01((p - 0.25) * 3.0)), ease_out_cubic(clamp01((p - 0.45) * 3.0))
    ex1, ey1 = tx + 85, ty - 75; ex2 = ex1 + 210
    r = int(10 + 6 * math.sin(p * 14))
    draw.ellipse([tx - r, ty - r, tx + r, ty + r], outline=(70, 230, 255, 190), width=2)
    draw.ellipse([tx - 6, ty - 6, tx + 6, ty + 6], fill=(70, 230, 255, 255))
    draw.line([(tx, ty), (int(tx + (ex1 - tx) * e1), int(ty + (ey1 - ty) * e1))], fill=(70, 230, 255, 255), width=3)
    if e2 > 0: draw.line([(ex1, ey1), (int(ex1 + (ex2 - ex1) * e2), ey1)], fill=(70, 230, 255, 255), width=3)
    if e3 > 0:
        a = int(255 * e3)
        draw.rounded_rectangle([ex1 + 6, ey1 - 56, ex2 + 20, ey1 - 8], radius=8, fill=(20, 28, 42, int(215 * e3)), outline=(70, 230, 255, a), width=1)
        draw.text((ex1 + 18, ey1 - 50), label, font=get_font(20, "bold"), fill=(255, 255, 255, a))
        draw.text((ex1 + 18, ey1 - 28), sub, font=get_font(15, "reg"), fill=(140, 225, 255, a))

def apply_glass_blur_roi(frame, x, y, w_box, h_box, p):
    h_img = frame.shape[0]; e = ease_out_back(clamp01(p * 2.4)); cy = max(10, min(h_img - h_box - 10, int(y + (1.0 - e) * 40)))
    roi = frame[cy:cy + h_box, x:x + w_box]; blurred = cv2.GaussianBlur(roi, (31, 31), 0)
    frame[cy:cy + h_box, x:x + w_box] = np.clip(blurred.astype(np.float32) * 0.65 + np.array([18, 24, 32]), 0, 255).astype(np.uint8)
    return cy

def draw_glass_card_ui(draw, x, cy, w_box, h_box, label, target_val, suffix, p):
    draw.rounded_rectangle([x, cy, x + w_box, cy + h_box], radius=16, outline=(180, 220, 255, 110), width=2)
    val = target_val * ease_out_cubic(clamp01(p * 1.4))
    draw.text((x + 24, cy + 20), label, font=get_font(18, "bold"), fill=(150, 200, 240, 240))
    draw.text((x + 24, cy + 48), f"{val:.1f}{suffix}", font=get_font(54, "bold"), fill=(255, 255, 255, 255))
    bar_w = int((w_box - 48) * clamp01(p * 1.4))
    draw.rounded_rectangle([x + 24, cy + h_box - 22, x + w_box - 24, cy + h_box - 14], radius=4, fill=(60, 75, 95, 160))
    if bar_w > 6: draw.rounded_rectangle([x + 24, cy + h_box - 22, x + 24 + bar_w, cy + h_box - 14], radius=4, fill=(70, 235, 175, 245))

def draw_lower_third(draw, h, tag, title, p):
    e = ease_out_cubic(p / 0.15) if p < 0.15 else (ease_out_cubic((1.0 - p) / 0.15) if p > 0.85 else 1.0)
    x0, y0 = int(60 - (1.0 - e) * 320), h - 175
    draw.rounded_rectangle([x0, y0, x0 + 410, y0 + 82], radius=12, fill=(18, 22, 32, 230), outline=(80, 95, 120, 140), width=1)
    draw.rounded_rectangle([x0, y0, x0 + 8, y0 + 82], radius=4, fill=(255, 90, 95, 255))
    draw.text((x0 + 24, y0 + 14), tag.upper(), font=get_font(16, "bold"), fill=(255, 110, 115, 255))
    draw.text((x0 + 24, y0 + 38), title, font=get_font(26, "bold"), fill=(255, 255, 255, 255))

def draw_pip_window(frame, p, t_sec):
    w = frame.shape[1]; e = ease_out_back(clamp01(p * 2.5)); pw, ph = 360, 210; px = int(w - pw - 50 + (1.0 - e) * 440); py = 140
    if px < w:
        pip = np.full((ph, pw, 3), (18, 22, 30), dtype=np.uint8)
        pts = [(int(20 + i * (pw - 40) / 17), int(ph - 35 - (40 + 35 * math.sin(t_sec * 3.0 + i * 0.45) + i * 4))) for i in range(18)]
        cv2.polylines(pip, [np.array(pts, dtype=np.int32)], False, (90, 235, 255), 3, cv2.LINE_AA)
        vis_w = min(pw, w - px)
        if vis_w > 0:
            frame[py:py + ph, max(0, px):max(0, px) + vis_w] = pip[:, :vis_w]
            cv2.rectangle(frame, (max(0, px), py), (max(0, px) + vis_w - 1, py + ph - 1), (110, 230, 255), 2)
    return frame

def draw_redacted_and_tracking(draw, w, p, t_sec):
    f = get_font(34, "bold"); msg_pre, msg_sec, msg_post = "ALGORITHM REWARDS ", "MICRO-MOTION", " EVERY 2 SECONDS"
    full = msg_pre + msg_sec + msg_post; bb = draw.textbbox((0, 0), full, font=f); x0 = (w - (bb[2] - bb[0])) // 2; y0 = 235
    b_pre = draw.textbbox((0, 0), msg_pre, font=f); b_sec = draw.textbbox((0, 0), msg_sec, font=f)
    sx = x0 + (b_pre[2] - b_pre[0]); sw = (b_sec[2] - b_sec[0]) + 14; sh = (b_sec[3] - b_sec[1]) + 16
    draw.text((x0, y0), full, font=f, fill=(235, 240, 250, 255))
    unredact = ease_out_expo(clamp01((p - 0.35) * 2.2)); bar_x = int((sx - 7) + sw * unredact); bar_w = int(sw * (1.0 - unredact))
    if bar_w > 3: draw.rectangle([bar_x, y0 - 2, bar_x + bar_w, y0 + sh], fill=(10, 10, 14, 255), outline=(255, 75, 85, 220), width=2)
    else: draw.rounded_rectangle([sx - 7, y0 - 2, sx + sw - 7, y0 + sh], radius=6, outline=(85, 245, 175, 230), width=2)
    bx = int(w // 2 - 140 + math.sin(t_sec * 1.8) * 90); by, bw, bh, c_len = 370, 280, 145, 26; col = (70, 235, 180, 240)
    for cx, cy, dx, dy in [(bx, by, 1, 1), (bx + bw, by, -1, 1), (bx, by + bh, 1, -1), (bx + bw, by + bh, -1, -1)]:
        draw.line([(cx, cy), (cx + dx * c_len, cy)], fill=col, width=4); draw.line([(cx, cy), (cx, cy + dy * c_len)], fill=col, width=4)
    draw.rounded_rectangle([bx, by - 30, bx + 205, by - 6], radius=4, fill=(70, 235, 180, 230))
    draw.text((bx + 8, by - 26), "TRACK_ID #04 // 99.2%", font=get_font(15, "mono"), fill=(10, 14, 20, 255))
    draw.text((bx + 36, by + 56), "AUTO-TRACK BOX", font=get_font(22, "bold"), fill=(200, 245, 235, 220))

def draw_data_infographics(draw, p):
    e = ease_out_cubic(clamp01(p * 1.6)); cx, cy, r = 340, 385, 115
    draw.arc([cx - r, cy - r, cx + r, cy + r], start=0, end=360, fill=(35, 45, 65, 220), width=20)
    val = 87.4 * e
    draw.arc([cx - r, cy - r, cx + r, cy + r], start=-90, end=-90 + int(360 * 0.874 * e), fill=(60, 225, 255, 255), width=20)
    v_str = f"{val:.1f}%"; f_big = get_font(46, "bold"); bb = draw.textbbox((0, 0), v_str, font=f_big)
    draw.text((cx - (bb[2] - bb[0]) // 2, cy - 28), v_str, font=f_big, fill=(255, 255, 255, 255))
    draw.text((cx - 72, cy + 26), "AVG WATCH TIME", font=get_font(15, "bold"), fill=(150, 200, 240, 230))
    bars_data = [("RAW BLACK CLIP", 0.24, (110, 120, 140, 220)), ("+ TEXT ONLY", 0.48, (90, 175, 255, 235)), ("+ FULL POLISH", 0.92, (70, 235, 175, 255))]
    bx, by, max_w = 580, 275, 520
    for idx, (lbl, target, col) in enumerate(bars_data):
        be = ease_out_cubic(clamp01((p - idx * 0.12) * 1.8)); y = by + idx * 88
        draw.text((bx, y), lbl, font=get_font(18, "bold"), fill=(230, 235, 245, 245))
        draw.text((bx + max_w - 60, y), f"{int(target * 100 * be)}%", font=get_font(18, "mono"), fill=col)
        draw.rounded_rectangle([bx, y + 30, bx + max_w, y + 54], radius=8, fill=(26, 32, 46, 230))
        bw = int(max_w * target * be)
        if bw > 10: draw.rounded_rectangle([bx, y + 30, bx + bw, y + 54], radius=8, fill=col)

def draw_social_comment_and_chat(draw, w, p):
    e1 = ease_out_back(clamp01(p * 2.5))
    if e1 > 0.05:
        cx, cy = 80, int(175 + (1.0 - e1) * 45)
        draw.rounded_rectangle([cx, cy, cx + 530, cy + 160], radius=16, fill=(24, 28, 38, 240), outline=(85, 105, 140, 180), width=1)
        draw.ellipse([cx + 22, cy + 24, cx + 72, cy + 74], fill=(60, 200, 255, 255))
        draw.text((cx + 38, cy + 36), "YT", font=get_font(18, "bold"), fill=(10, 15, 25, 255))
        draw.text((cx + 88, cy + 26), "@pro_editor  •  2h ago", font=get_font(16, "bold"), fill=(160, 185, 220, 240))
        draw.text((cx + 88, cy + 54), '"Adding micro-motion doubled my AVD!"', font=get_font(20, "bold"), fill=(255, 255, 255, 255))
        likes = int(1420 * ease_out_cubic(clamp01(p * 1.5)))
        draw.rounded_rectangle([cx + 88, cy + 104, cx + 215, cy + 136], radius=14, fill=(38, 48, 68, 240))
        draw.text((cx + 104, cy + 111), f"+ {likes:,} LIKES", font=get_font(15, "mono"), fill=(90, 235, 175, 255))

    msgs = [(True, "Can Python really do AE motion?", 0.15), (False, "Yes. OpenCV + PIL + FFmpeg.", 0.40), (False, "Zero templates needed.", 0.65)]
    for idx, (is_left, txt, t_start) in enumerate(msgs):
        if p < t_start: continue
        me = ease_out_back(clamp01((p - t_start) * 3.2))
        y = 200 + idx * 92 + int((1.0 - me) * 20); bx = 680 if is_left else 740
        bg = (42, 48, 64, 245) if is_left else (25, 130, 255, 245)
        draw.rounded_rectangle([bx, y, bx + 440, y + 66], radius=18, fill=bg)
        draw.text((bx + 22, y + 20), txt, font=get_font(20, "bold"), fill=(255, 255, 255, 255))

def draw_paper_clipping(draw, w, h, p):
    e = ease_out_cubic(clamp01(p * 2.2))
    card = Image.new("RGBA", (720, 280), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([0, 0, 719, 279], radius=12, fill=(242, 238, 226, 248), outline=(195, 185, 165, 255), width=3)
    cd.text((34, 26), "DOCUMENTARY ARCHIVE // REPORT #2026", font=get_font(16, "mono"), fill=(110, 95, 80, 255))
    cd.line([(34, 58), (685, 58)], fill=(185, 175, 155, 255), width=2)
    cd.text((34, 78), "Retention Drops 52% Without", font=get_font(36, "bold"), fill=(25, 28, 34, 255))
    hi_p = ease_out_cubic(clamp01((p - 0.30) * 2.2))
    if hi_p > 0.02: cd.rounded_rectangle([30, 128, 30 + int(560 * hi_p), 178], radius=4, fill=(255, 230, 55, 220))
    cd.text((34, 132), "Dynamic Visual Anchors", font=get_font(36, "bold"), fill=(20, 22, 26, 255))
    cd.text((34, 205), "Study across 14,000 faceless channels confirms pattern interrupts.", font=get_font(19, "reg"), fill=(70, 75, 85, 255))
    rot = card.rotate(-2.5 * e, expand=True, resample=Image.Resampling.BICUBIC)
    draw._image.alpha_composite(rot, ((w - rot.width) // 2, int((h - rot.height) // 2 + (1.0 - e) * 120)))

def draw_node_graph_and_radar(draw, w, p):
    nodes = [(190, 260, "HOOK"), (420, 195, "PACING"), (420, 345, "SFX"), (280, 480, "CALLOUTS"), (520, 465, "PAYOFF")]
    edges = [(0, 1), (0, 2), (1, 4), (2, 3), (3, 4)]
    for i, (a, b) in enumerate(edges):
        ee = ease_out_cubic(clamp01((p - i * 0.1) * 2.5))
        if ee > 0:
            x1, y1, _ = nodes[a]; x2, y2, _ = nodes[b]
            draw.line([(x1, y1), (int(x1 + (x2 - x1) * ee), int(y1 + (y2 - y1) * ee))], fill=(70, 220, 255, 220), width=3)
    for i, (nx, ny, lbl) in enumerate(nodes):
        ne = ease_out_back(clamp01((p - i * 0.08) * 3.0))
        if ne > 0.05:
            r = int(42 * min(1.0, ne))
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(20, 28, 42, 245), outline=(80, 235, 255, 255), width=3)
            f = get_font(14, "bold"); bb = draw.textbbox((0, 0), lbl, font=f)
            draw.text((nx - (bb[2] - bb[0]) // 2, ny - 8), lbl, font=f, fill=(255, 255, 255, 255))

    cx, cy, max_r = 930, 365, 165
    labels = ["PACING", "AUDIO", "HOOKS", "VISUALS", "STORY"]; vals = [0.92, 0.88, 0.96, 0.90, 0.84]
    re = ease_out_cubic(clamp01(p * 1.6))
    for ring in [0.33, 0.66, 1.0]:
        pts = [(cx + math.cos(-math.pi / 2 + 2 * math.pi * k / 5) * max_r * ring,
                cy + math.sin(-math.pi / 2 + 2 * math.pi * k / 5) * max_r * ring) for k in range(5)]
        draw.polygon(pts, outline=(50, 65, 95, 190))
    poly = [(cx + math.cos(-math.pi / 2 + 2 * math.pi * k / 5) * max_r * vals[k] * re,
             cy + math.sin(-math.pi / 2 + 2 * math.pi * k / 5) * max_r * vals[k] * re) for k in range(5)]
    draw.polygon(poly, fill=(60, 225, 255, 90), outline=(80, 240, 255, 255))
    for k, lbl in enumerate(labels):
        lx = cx + math.cos(-math.pi / 2 + 2 * math.pi * k / 5) * (max_r + 36)
        ly = cy + math.sin(-math.pi / 2 + 2 * math.pi * k / 5) * (max_r + 24)
        f = get_font(15, "bold"); bb = draw.textbbox((0, 0), lbl, font=f)
        draw.text((lx - (bb[2] - bb[0]) // 2, ly - 8), lbl, font=f, fill=(220, 235, 255, 240))

def draw_map_route_and_timeline(draw, w, p):
    x1, y1, x2, y2, ctrl_x, ctrl_y = 220, 310, 1040, 230, 630, 95
    draw.ellipse([x1 - 9, y1 - 9, x1 + 9, y1 + 9], fill=(80, 235, 175, 255))
    draw.text((x1 - 45, y1 + 16), "ORIGIN // NYC", font=get_font(16, "mono"), fill=(150, 240, 200, 240))
    draw.ellipse([x2 - 9, y2 - 9, x2 + 9, y2 + 9], fill=(255, 95, 105, 255))
    draw.text((x2 - 55, y2 + 16), "TARGET // TYO", font=get_font(16, "mono"), fill=(255, 165, 170, 240))
    steps = int(40 * ease_in_out_cubic(clamp01(p * 1.4)))
    pts = [((1 - u)**2 * x1 + 2 * (1 - u) * u * ctrl_x + u**2 * x2,
            (1 - u)**2 * y1 + 2 * (1 - u) * u * ctrl_y + u**2 * y2) for u in (i / 40.0 for i in range(steps + 1))]
    if len(pts) >= 2:
        draw.line(pts, fill=(90, 235, 255, 245), width=4)
        hx, hy = pts[-1]; draw.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=(255, 255, 255, 255))
    dist_km = int(10840 * ease_in_out_cubic(clamp01(p * 1.4)))
    draw.text((545, 235), f"{dist_km:,} KM", font=get_font(30, "mono"), fill=(90, 235, 255, 255))

    ty = 520
    draw.line([(160, ty), (w - 160, ty)], fill=(55, 70, 95, 230), width=4)
    prog_x = int(160 + (w - 320) * ease_out_cubic(clamp01(p * 1.2)))
    draw.line([(160, ty), (prog_x, ty)], fill=(255, 205, 55, 255), width=4)
    for idx, yr in enumerate(["2020", "2022", "2024", "2026"]):
        yx = int(160 + idx * (w - 320) / 3); active = prog_x >= yx - 5
        draw.ellipse([yx - 11, ty - 11, yx + 11, ty + 11], fill=(255, 205, 55, 255) if active else (35, 45, 65, 255), outline=(255, 255, 255, 200), width=2)
        draw.text((yx - 24, ty + 20), yr, font=get_font(18, "bold"), fill=(255, 255, 255, 255) if active else (120, 135, 160, 200))

def draw_keycaps_voice_toast(draw, w, p, bars, t_sec):
    te = ease_out_back(clamp01(p * 2.8)); ty = int(108 - (1.0 - te) * 140)
    draw.rounded_rectangle([w // 2 - 240, ty, w // 2 + 240, ty + 62], radius=18, fill=(24, 30, 44, 240), outline=(100, 150, 220, 180), width=1)
    draw.ellipse([w // 2 - 220, ty + 16, w // 2 - 190, ty + 46], fill=(70, 235, 175, 255))
    draw.text((w // 2 - 175, ty + 12), "RETENTION TOAST ALERT", font=get_font(14, "bold"), fill=(140, 235, 195, 255))
    draw.text((w // 2 - 175, ty + 32), "+42% Watch Time Detected", font=get_font(17, "bold"), fill=(255, 255, 255, 255))

    for idx, k in enumerate(["CTRL", "SHIFT", "FX"]):
        pressed = p > (0.25 + idx * 0.2); dy = 6 if pressed else 0; x, y = 150 + idx * 145, 330 + dy
        if not pressed: draw.rounded_rectangle([x, y + 8, x + 122, y + 92], radius=14, fill=(30, 36, 50, 255))
        draw.rounded_rectangle([x, y, x + 122, y + 84], radius=14, fill=(70, 220, 255, 255) if pressed else (48, 56, 76, 255), outline=(180, 220, 255, 180), width=2)
        f = get_font(26, "bold"); bb = draw.textbbox((0, 0), k, font=f)
        draw.text((x + (122 - (bb[2] - bb[0])) // 2, y + 26), k, font=f, fill=(10, 15, 25, 255) if pressed else (245, 250, 255, 255))

    vx, vy = 930, 375; energy = float(np.mean(bars))
    for ring_i, mul in enumerate([1.0, 1.35, 1.7]):
        rr = int((55 + energy * 45) * mul + 5 * math.sin(t_sec * 8 + ring_i))
        draw.ellipse([vx - rr, vy - rr, vx + rr, vy + rr], outline=(90, 225, 255, 220 - ring_i * 65), width=3)
    draw.ellipse([vx - 38, vy - 38, vx + 38, vy + 38], fill=(60, 210, 255, 235))
    draw.text((vx - 28, vy - 10), "VOICE", font=get_font(17, "bold"), fill=(10, 15, 25, 255))

    rem = max(0.0, 3.0 * (1.0 - p))
    draw.rounded_rectangle([150, 480, 440, 540], radius=14, fill=(24, 28, 40, 235), outline=(255, 175, 55, 220), width=2)
    draw.text((175, 496), f"TIMER  {rem:04.2f}s", font=get_font(26, "mono"), fill=(255, 200, 75, 255))

def draw_split_and_cta(src: FrameSource, draw, p):
    raw = src.get(0); h, w = raw.shape[:2]
    split_x = int(w * (0.20 + 0.60 * ease_in_out_cubic(clamp01(p * 1.25))))
    cv2.putText(raw, "BEFORE: RAW CLIP", (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (130, 135, 150), 2, cv2.LINE_AA)
    polished = fx_chromatic_aberration(fx_scanlines(src.get(2), 0.16), shift_px=4)
    cv2.putText(polished, "AFTER: POLISH + CA", (w - 470, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 235, 255), 2, cv2.LINE_AA)
    out = raw.copy(); out[:, split_x:] = polished[:, split_x:]
    cv2.line(out, (split_x, 105), (split_x, h - 70), (255, 215, 65), 3)

    ce = ease_out_back(clamp01((p - 0.25) * 2.2))
    if ce > 0.05:
        pw, ph = int(430 * min(1.05, ce)), int(82 * min(1.05, ce))
        px, py = (w - pw) // 2, int(h * 0.65)
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=41, fill=(245, 45, 65, 245), outline=(255, 255, 255, 210), width=2)
        if ce > 0.65:
            cta_txt = "SUBSCRIBE // TURN ON ALERTS"; f_cta = get_font(22, "bold"); cb = draw.textbbox((0, 0), cta_txt, font=f_cta)
            draw.text(((w - (cb[2] - cb[0])) // 2, py + (ph - (cb[3] - cb[1])) // 2 - 4), cta_txt, font=f_cta, fill=(255, 255, 255, 255))
    return out

def draw_hud(draw, w, h, fps, global_p, chapters, active_title, active_fx, bars, t_sec):
    draw.rectangle([0, 0, w, 6], fill=(30, 35, 48, 220))
    pw = int(w * clamp01(global_p))
    draw.rectangle([0, 0, pw, 6], fill=(60, 225, 255, 255))
    draw.ellipse([pw - 6, 0, pw + 6, 10], fill=(255, 255, 255, 255))
    total_dur = chapters[-1][3]
    for _, _, st, _ in chapters[1:]:
        tx = int((st / total_dur) * w)
        draw.line([(tx, 0), (tx, 8)], fill=(12, 14, 20, 255), width=3)
    draw.rounded_rectangle([28, 22, 655, 92], radius=10, fill=(14, 18, 26, 215), outline=(70, 90, 120, 130), width=1)
    dot_a = 255 if int(t_sec * 2.5) % 2 == 0 else 70
    draw.ellipse([44, 38, 56, 50], fill=(255, 65, 75, dot_a))
    draw.text((66, 33), active_title, font=get_font(19, "bold"), fill=(255, 255, 255, 245))
    draw.text((44, 60), f"FX: {active_fx}", font=get_font(15, "mono"), fill=(115, 230, 255, 230))
    bx0, by0 = w - 185, h - 52
    for i, val in enumerate(bars):
        bh = int(6 + val * 28); x = bx0 + i * 9
        draw.rounded_rectangle([x, by0 - bh, x + 5, by0], radius=2, fill=(70, 230, 255, 200))
    tc = f"{int(t_sec // 60):02d}:{t_sec % 60:05.2f}"
    draw.text((bx0, by0 + 6), f"TC {tc} // {fps}FPS", font=get_font(13, "mono"), fill=(150, 165, 185, 210))

# ==============================================================================
# 8. 16-SCENE MASTER TIMELINE (74.5 SECONDS SHOWCASING 45+ EFFECTS)
# ==============================================================================
SCENES = [
    ("01 // HOOK & CAMERA DYNAMICS", "Punch-Zoom + Shake + Slam Text + Letterbox", 0.0, 4.5),
    ("02 // KINETIC TYPOGRAPHY", "Masked Slide + Karaoke Word Pop + Highlighter", 4.5, 10.0),
    ("03 // TERMINAL & DECODE FX", "Typewriter + Glitch Scramble + Tick SFX", 10.0, 14.5),
    ("04 // CALLOUTS, GLASS & SPOTLIGHT", "Elbow Pointer + Frosted Glass + Dim + PiP", 14.5, 20.5),
    ("05 // PRO TRANSITIONS PART 1", "Whip Pan | Zoom-Through | Flash | Slash | Glitch", 20.5, 25.5),
    ("06 // PRO TRANSITIONS PART 2", "Iris | Blinds | Radial | Luma Burn | Film Roll | Mosaic", 25.5, 31.5),
    ("07 // 3D TEXT, NEON & STAMP", "3D Block Extrude + Neon Flicker + Stamp Slam", 31.5, 36.0),
    ("08 // ODOMETER, CITATION & TICKER", "Rolling $ Counter + Citation Tag + News Ticker", 36.0, 40.0),
    ("09 // REDACTED & AI TRACKING", "Censor Bar Unredact + Corner Track + Mosaic ROI", 40.0, 44.0),
    ("10 // DATA RINGS & BAR CHARTS", "Radial Gauge + Staggered Comparison Bars", 44.0, 48.0),
    ("11 // SOCIAL & CHAT BUBBLES", "YouTube Comment Card + SMS Chat Cascade", 48.0, 52.0),
    ("12 // PAPER CLIPPING & TILT-SHIFT", "3D Tilt + Newspaper Highlight + Depth-of-Field", 52.0, 56.0),
    ("13 // MIND-MAP & RADAR CHART", "Node Network Graph + 5-Axis Spider Polygon", 56.0, 60.0),
    ("14 // MAP ROUTE & ERA TIMELINE", "Bezier Flight Arc + History Pin Scrubber", 60.0, 64.0),
    ("15 // VHS, CCTV & SPEED LINES", "VHS Tape Noise | Night-Vision | Anime Speed + Pulse", 64.0, 68.5),
    ("16 // TOAST, KEYCAPS, ORB & CTA", "Toast + Keycaps + Voice Orb + Split Wipe + CTA", 68.5, 74.5),
]
TOTAL_DUR = SCENES[-1][3]

def build_sfx():
    sfx = ProceduralSFX(TOTAL_DUR)
    sfx.add_riser(0.0, 0.55, 0.22); sfx.add_thump(0.55, 0.6)
    sfx.add_whoosh(2.2, 0.3, 0.3); sfx.add_thump(2.3, 0.45)
    sfx.add_whoosh(4.35, 0.35); sfx.add_pop(4.7)
    for k in range(5): sfx.add_pop(6.3 + k * 0.38, 580 + k * 40, 0.28)
    sfx.add_whoosh(8.4, 0.25, 0.25); sfx.add_whoosh(9.85, 0.35)
    for k in range(24): sfx.add_tick(10.3 + k * 0.085, 0.14)
    sfx.add_pop(12.6, 720); sfx.add_whoosh(14.35, 0.35)
    sfx.add_pop(14.8, 600); sfx.add_pop(16.2, 750); sfx.add_whoosh(18.0, 0.3, 0.28)
    for t_cut in [20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5, 27.5, 28.5, 29.5, 30.5]:
        sfx.add_whoosh(t_cut - 0.12, 0.28, 0.35); sfx.add_thump(t_cut, 0.32)
    sfx.add_shutter_slam(33.3, 0.50)
    sfx.add_chime(38.0, 0.30); sfx.add_pop(41.4, 780)
    sfx.add_pop(44.8, 620); sfx.add_pop(48.6, 680); sfx.add_pop(49.6, 740); sfx.add_pop(50.6, 800)
    sfx.add_whoosh(52.1, 0.35); sfx.add_beep(56.4); sfx.add_beep(57.2, 1520)
    sfx.add_whoosh(60.2, 0.35); sfx.add_static_burst(64.2, 0.22)
    sfx.add_pop(69.0, 720); sfx.add_tick(69.6); sfx.add_tick(70.3); sfx.add_chime(72.5, 0.35)
    return sfx

def render_scene_frame(s_idx, t, local_t, dur, layer, draw, src: FrameSource, cache: PolishCache):
    w, h = src.w, src.h
    p = clamp01(local_t / dur)

    if s_idx == 0:
        frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.08 * p, dx=12 * p)
        frame = fx_punch_zoom(frame, local_t - 0.55, 0.22, 0.45)
        frame = fx_camera_shake(frame, local_t - 0.55, 18, 0.40)
        frame = fx_letterbox(frame, ease_out_cubic(min(1.0, local_t / 0.8)))
        if local_t >= 0.55: draw_slam_text(draw, w, h, "STOP BORING EDITS", (local_t - 0.55) / 1.5, "Applied on top of ANY black or raw footage")
        if local_t >= 1.4: draw_lower_third(draw, h, "Module 01", "Camera Energy & Slam Typography", clamp01((local_t - 1.4) / 2.8))
        return frame
    elif s_idx == 1:
        frame = fx_zoom_pan(src.get(1), zoom=1.05 - 0.05 * p)
        if local_t < 1.8: draw_masked_slide_text(draw, w, h, "MASKED REVEAL", "Zero-Cut Floor Wipe Typography", local_t / 1.8)
        elif local_t < 3.9:
            words = ["MAKE", "EVERY", "WORD", "POP", "HARDER"]; wp = (local_t - 1.8) / 2.1
            idx = min(len(words) - 1, int(wp * len(words)))
            draw_karaoke_captions(draw, w, h, words, idx, (wp * len(words)) - idx)
        else: draw_highlighter_phrase(draw, w, "Boost viewer retention by ", "3.4x automatically", (local_t - 3.9) / 1.6)
        return frame
    elif s_idx == 2:
        frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.06 * p)
        draw_typewriter(draw, w, "ffmpeg -f rawvideo -pix_fmt rgb24 -i - out.mp4", local_t / 2.6, t)
        if local_t > 2.2: draw_scramble_decode(draw, w, "SYSTEM OVERRIDE // READY", (local_t - 2.2) / 2.0)
        return frame
    elif s_idx == 3:
        frame = fx_zoom_pan(src.get(2), zoom=1.0 + 0.05 * p)
        frame = cache.spotlight(frame, pulse=t)
        draw_callout_pointer(draw, 410, 380, "KEY FOCUS POINT", "Auto-tracked elbow callout", clamp01(local_t / 2.5))
        if local_t > 1.3:
            gp = (local_t - 1.3) / 3.0; cy = apply_glass_blur_roi(frame, 110, 445, 340, 155, gp)
            draw_glass_card_ui(draw, 110, cy, 340, 155, "RETENTION LIFT", 94.8, "%", gp)
        if local_t > 2.8: frame = draw_pip_window(frame, (local_t - 2.8) / 2.5, t)
        return frame
    elif s_idx == 4:
        k = min(4, int(local_t / 1.0)); sub_p = clamp01((local_t - k * 1.0) / 0.55)
        fa = src.get(0); cv2.putText(fa, f"CLIP A // TRANSITION #{k+1}", (340, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (90, 95, 110), 3, cv2.LINE_AA)
        fb = src.get(2); names = ["WHIP PAN + BLUR", "HYPER ZOOM-THROUGH", "EXPOSURE FLASH CUT", "ANGLED SLASH WIPE", "RGB GLITCH SLICE"]
        cv2.putText(fb, names[k], (340, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (90, 235, 255), 3, cv2.LINE_AA)
        if k == 3: return trans_angled_wipe(fa, fb, sub_p, cache)
        return [trans_whip_pan, trans_zoom_through, trans_flash_cut, None, trans_glitch_cut][k](fa, fb, sub_p)
    elif s_idx == 5:
        k = min(5, int(local_t / 1.0)); sub_p = clamp01((local_t - k * 1.0) / 0.65)
        fa = src.get(1); cv2.putText(fa, f"CLIP A // SUITE #{k+6}", (350, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 105, 120), 3, cv2.LINE_AA)
        fb = src.get(2); names = ["IRIS CIRCLE WIPE", "VENETIAN BLINDS", "RADIAL RADAR SWEEP", "LUMA BURN DISSOLVE", "FILM REEL ROLL", "PIXEL MOSAIC CUT"]
        cv2.putText(fb, names[k], (350, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 215, 70), 3, cv2.LINE_AA)
        if k == 0: return trans_iris_wipe(fa, fb, sub_p, cache)
        if k == 1: return trans_blinds_wipe(fa, fb, sub_p, cache)
        if k == 2: return trans_radial_sweep(fa, fb, sub_p, cache)
        if k == 3: return trans_luma_dissolve(fa, fb, sub_p, cache)
        if k == 4: return trans_film_roll(fa, fb, sub_p)
        return trans_pixel_dissolve(fa, fb, sub_p)
    elif s_idx == 6:
        frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.05 * p)
        frame = fx_camera_shake(frame, local_t - 1.8, 16, 0.35)
        draw_3d_block_text(draw, w, "3D BLOCK POP", p)
        draw_neon_flicker(layer, w, "NEON SIGN FLICKER", p, t)
        if local_t > 1.8: draw_verified_stamp(draw, w, h, "VERIFIED", (local_t - 1.8) / 1.5)
        return frame
    elif s_idx == 7:
        frame = fx_zoom_pan(src.get(2), zoom=1.0 + 0.06 * p)
        draw_odometer_counter(draw, w, 142850, p)
        draw_source_citation(draw, w, h, "SOURCE: YOUTUBE RETENTION LAB // 2026", p)
        draw_news_ticker(draw, w, h, "BREAKING: CHANNELS USING MICRO-ANIMATIONS SEE +64% HIGHER RETENTION ACROSS SHORTS & LONG-FORM...", t)
        return frame
    elif s_idx == 8:
        frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.07 * p)
        frame = fx_mosaic_censor(frame, 880, 370, 210, 145, block=18)
        draw_redacted_and_tracking(draw, w, p, t)
        return frame
    elif s_idx == 9:
        frame = fx_zoom_pan(src.get(1), zoom=1.04 - 0.04 * p)
        draw_data_infographics(draw, p)
        return frame
    elif s_idx == 10:
        frame = fx_zoom_pan(src.get(2), zoom=1.0 + 0.04 * p)
        draw_social_comment_and_chat(draw, w, p)
        return frame
    elif s_idx == 11:
        frame = fx_tilt_shift(fx_perspective_tilt(src.get(2), yaw_deg=10 * math.sin(p * math.pi), pitch_deg=3))
        draw_paper_clipping(draw, w, h, p)
        return frame
    elif s_idx == 12:
        frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.05 * p)
        draw_node_graph_and_radar(draw, w, p)
        return frame
    elif s_idx == 13:
        frame = fx_zoom_pan(src.get(1), zoom=1.0 + 0.05 * p)
        draw_map_route_and_timeline(draw, w, p)
        return frame
    elif s_idx == 14:
        if local_t < 1.5:
            frame = fx_vhs_tape(src.get(2), t)
            draw.text((130, 560), "REC  VHS_1998 // TRACKING", font=get_font(28, "mono"), fill=(255, 240, 220, 235))
            return frame
        elif local_t < 3.0:
            frame = fx_cctv_nightvision(src.get(0), t)
            draw.text((130, 560), "CAM_04 // NIGHT-VISION", font=get_font(28, "mono"), fill=(110, 255, 160, 235))
            return frame
        else:
            frame = fx_edge_pulse(fx_anime_speed_lines(src.get(2), t), t)
            draw_slam_text(draw, w, h, "HYPE SPEED LINES", (local_t - 3.0) / 1.0, "+ Beat-Synced Edge Pulse")
            return frame
    else:
        if local_t < 2.8:
            frame = fx_zoom_pan(src.get(0), zoom=1.0 + 0.05 * p)
            draw_keycaps_voice_toast(draw, w, local_t / 2.8, np.array([0.4 + 0.3 * math.sin(t * 7)]), t)
            return frame
        return draw_split_and_cta(src, draw, (local_t - 2.8) / (dur - 2.8))

def render_full_frame_at_t(t, fps, sfx, src: FrameSource, cache: PolishCache):
    w, h = src.w, src.h
    s_idx = next(i for i, (_, _, st, en) in enumerate(SCENES) if st <= t < en)
    name, fx_desc, st, en = SCENES[s_idx]
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    frame = render_scene_frame(s_idx, t, t - st, en - st, layer, draw, src, cache)
    if s_idx > 0 and (t - st) < 0.28:
        _, _, pst, pen = SCENES[s_idx - 1]
        dl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        pf = pil_paste_overlay(render_scene_frame(s_idx - 1, t, pen - pst - 0.01, pen - pst, dl, ImageDraw.Draw(dl), src, cache), dl)
        frame = trans_whip_pan(pf, pil_paste_overlay(frame, layer), (t - st) / 0.28)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0)); draw = ImageDraw.Draw(layer)
    frame = cache.film_polish(frame, t)
    draw_hud(draw, w, h, fps, t / TOTAL_DUR, SCENES, name, fx_desc, sfx.get_energy(t, 12), t)
    return pil_paste_overlay(frame, layer)

def generate_storyboard(fps, sfx, src: FrameSource, cache: PolishCache, out_path: str):
    samples = [
        (2.80, "01 // Slam + Letterbox + Lower3rd"),
        (5.50, "02a // Masked Floor-Wipe Text"),
        (7.50, "02b // Karaoke Word-Pop"),
        (9.30, "02c // Highlighter Marker Swipe"),
        (13.2, "03 // Typewriter + Scramble Decode"),
        (16.8, "04a // Spotlight + Callout + Glass"),
        (19.5, "04b // PiP Chart + Stat Card"),
        (23.7, "05 // Angled Slash Transition"),
        (26.9, "06a // Venetian Blinds Wipe"),
        (28.0, "06b // Radial Radar Wipe"),
        (29.0, "06c // Luma Burn Dissolve"),
        (29.8, "06d // Film Reel Roll Wipe"),
        (33.9, "07 // 3D Text + Neon + Stamp"),
        (38.8, "08 // Odometer + Cite + Ticker"),
        (42.2, "09 // Redact + Track + Mosaic"),
        (46.8, "10 // Radial Ring + Bar Chart"),
        (51.0, "11 // YT Comment + SMS Chat"),
        (54.8, "12 // Paper Clip + 3D Tilt-Shift"),
        (58.8, "13 // Mind-Map + Radar Polygon"),
        (63.0, "14 // Map Arc + Era Timeline"),
        (64.8, "15a // VHS Tape Noise + Bleed"),
        (66.2, "15b // CCTV Night-Vision"),
        (67.8, "15c // Anime Speed + Edge Pulse"),
        (72.5, "16 // Split Wipe + CA + CTA"),
    ]
    cols, rows, tw, th, pad, header_h = 4, 6, 360, 202, 14, 60
    cw, ch = cols * tw + (cols + 1) * pad, header_h + rows * (th + 24) + pad
    sheet = Image.new("RGB", (cw, ch), (10, 12, 18))
    sd = ImageDraw.Draw(sheet)
    sd.text((pad, 14), "FACELESS VIDEO FULL SUITE // 24-PANEL STORYBOARD (45+ REUSABLE FX)", font=get_font(24, "bold"), fill=(90, 235, 255))
    for idx, (ts, caption) in enumerate(samples):
        r, c = divmod(idx, cols)
        x, y = pad + c * (tw + pad), header_h + r * (th + 24)
        fr = render_full_frame_at_t(ts, fps, sfx, src, cache)
        sheet.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        sd.rectangle([x, y, x + tw - 1, y + th - 1], outline=(50, 65, 90), width=1)
        sd.text((x + 4, y + th + 4), f"{caption} ({ts:.1f}s)", font=get_font(12, "mono"), fill=(200, 215, 235))
    sheet.save(out_path)
    return sheet

def main():
    parser = argparse.ArgumentParser(description="Full-Suite Faceless Video Retention Effects")
    parser.add_argument("--bg", choices=["grid", "black"], default="grid", help="Background mode without --input")
    parser.add_argument("--input", type=str, default=None, help="Real video file to overlay effects onto")
    parser.add_argument("--fps", type=int, default=60, help="Output framerate (30 or 60)")
    parser.add_argument("--out", type=str, default="faceless_full_suite.mp4", help="Output MP4 path")
    parser.add_argument("--storyboard", type=str, default="storyboard.png", help="Output 24-panel storyboard PNG")
    parser.add_argument("--storyboard-only", action="store_true", help="Only render storyboard.png preview")
    args = parser.parse_args()

    w, h = 1280, 720
    src = FrameSource(w, h, bg_mode=args.bg, input_video=args.input)
    cache = PolishCache(w, h)
    sfx = build_sfx()

    print(f"1/3 Generating {args.storyboard}...")
    generate_storyboard(args.fps, sfx, src, cache, args.storyboard)
    print(f"    Saved {args.storyboard}")

    if args.storyboard_only:
        return

    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg not found on PATH.")
        sys.exit(1)

    t0 = time.time()
    tmp_wav = "_temp_sfx.wav"
    sfx.save_wav(tmp_wav, TOTAL_DUR)

    total_frames = int(TOTAL_DUR * args.fps)
    print(f"2/3 Rendering {total_frames} frames ({w}x{h} @ {args.fps}fps) -> {args.out}")
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(args.fps), "-i", "-",
        "-i", tmp_wav, "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", args.out,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for f_idx in range(total_frames):
        frame = render_full_frame_at_t(f_idx / args.fps, args.fps, sfx, src, cache)
        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    err = proc.stderr.read().decode(errors="ignore")
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    if ret != 0:
        print("FFmpeg failed:\n", err)
        sys.exit(1)
    print(f"3/3 Done in {time.time() - t0:.2f}s -> {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")

if __name__ == "__main__":
    main()
