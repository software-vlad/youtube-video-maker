"""
bob_ross_studio.py
A complete, self-contained wet-on-wet oil painting engine, Bob Ross scene composition,
2.5D tool sprite renderer, easel compositor, procedural ASMR audio generator, and
broadcast-style 720p24 paint-through video pipeline in a single file.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
import shutil
import subprocess
import time
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, lfilter

# =============================================================================
# 1. PIGMENTS & KUBELKA-MUNK SUBTRACTIVE MIXING
# =============================================================================

@dataclass(frozen=True)
class Pigment:
    name: str
    display_name: str
    rgb: tuple[float, float, float]
    opacity_index: float = 0.85
    viscosity: float = 0.75

    @property
    def arr(self) -> np.ndarray:
        return np.array(self.rgb, dtype=np.float32)

    @property
    def rgb_u8(self) -> tuple[int, int, int]:
        return tuple(int(np.clip(round(c * 255.0), 0, 255)) for c in self.rgb)

    @property
    def bgr_u8(self) -> tuple[int, int, int]:
        r, g, b = self.rgb_u8
        return (b, g, r)


PALETTE: dict[str, Pigment] = {
    "titanium_white":   Pigment("titanium_white",   "Titanium White",   (0.97, 0.96, 0.93), 0.98, 0.96),
    "liquid_white":     Pigment("liquid_white",     "Liquid White",     (0.98, 0.97, 0.95), 0.72, 0.25),
    "prussian_blue":    Pigment("prussian_blue",    "Prussian Blue",    (0.04, 0.14, 0.34), 0.78, 0.78),
    "phthalo_blue":     Pigment("phthalo_blue",     "Phthalo Blue",     (0.05, 0.22, 0.56), 0.65, 0.75),
    "lavender_mist":    Pigment("lavender_mist",    "Mountain Mixture", (0.50, 0.44, 0.64), 0.80, 0.80),
    "alizarin_crimson": Pigment("alizarin_crimson", "Alizarin Crimson", (0.48, 0.06, 0.15), 0.62, 0.74),
    "bright_red":       Pigment("bright_red",       "Bright Red",       (0.84, 0.19, 0.14), 0.88, 0.82),
    "cadmium_yellow":   Pigment("cadmium_yellow",   "Cadmium Yellow",   (0.96, 0.82, 0.14), 0.92, 0.84),
    "indian_yellow":    Pigment("indian_yellow",    "Indian Yellow",    (0.92, 0.57, 0.08), 0.70, 0.76),
    "yellow_ochre":     Pigment("yellow_ochre",     "Yellow Ochre",     (0.80, 0.56, 0.20), 0.90, 0.86),
    "sap_green":        Pigment("sap_green",        "Sap Green",        (0.14, 0.31, 0.11), 0.72, 0.78),
    "phthalo_green":    Pigment("phthalo_green",    "Phthalo Green",    (0.04, 0.28, 0.22), 0.64, 0.76),
    "van_dyke_brown":   Pigment("van_dyke_brown",   "Van Dyke Brown",   (0.18, 0.11, 0.08), 0.86, 0.88),
    "dark_sienna":      Pigment("dark_sienna",      "Dark Sienna",      (0.36, 0.15, 0.09), 0.82, 0.82),
    "midnight_black":   Pigment("midnight_black",   "Midnight Black",   (0.05, 0.05, 0.07), 0.92, 0.88),
}


def mix_pigments(*specs: tuple[str, float]) -> np.ndarray:
    """Subtractive Kubelka-Munk pigment mixing."""
    total_w = sum(w for _, w in specs)
    if total_w <= 1e-8:
        return PALETTE["titanium_white"].arr.copy()

    ks_sum = np.zeros(3, dtype=np.float32)
    lin_sum = np.zeros(3, dtype=np.float32)
    lum_max = 0.0

    for name, w in specs:
        wn = float(w) / total_w
        rgb = np.clip(PALETTE[name].arr, 0.02, 0.99)
        lin = rgb * rgb
        ks = ((1.0 - lin) ** 2) / (2.0 * lin)
        ks_sum += wn * ks
        lin_sum += wn * lin
        lum_max = max(lum_max, float(lin.max()))

    r_km = np.clip(1.0 + ks_sum - np.sqrt(ks_sum * ks_sum + 2.0 * ks_sum), 0.0, 1.0)
    w_lin = 0.22 * lum_max
    out_lin = (1.0 - w_lin) * r_km + w_lin * lin_sum
    return np.sqrt(np.clip(out_lin, 0.0, 1.0)).astype(np.float32)


def _fast_km_mix(c1: np.ndarray, c2: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Fast vectorized Kubelka-Munk mix with gamma=2 approximation."""
    lin1 = np.clip(c1, 0.02, 0.99)
    lin1 = lin1 * lin1
    lin2 = np.clip(c2, 0.02, 0.99)
    lin2 = lin2 * lin2
    ks1 = ((1.0 - lin1) ** 2) / (2.0 * lin1)
    ks2 = ((1.0 - lin2) ** 2) / (2.0 * lin2)
    ks = ks1 + t * (ks2 - ks1)
    r_km = np.clip(1.0 + ks - np.sqrt(ks * (ks + 2.0)), 0.0, 1.0)
    r_lin = lin1 + t * (lin2 - lin1)
    lum = np.maximum(lin1.max(axis=-1, keepdims=True), lin2.max(axis=-1, keepdims=True))
    w_lin = 0.22 * lum
    out_lin = r_km + w_lin * (r_lin - r_km)
    return np.sqrt(np.clip(out_lin, 0.0, 1.0))


# =============================================================================
# 2. PHYSICAL WET-ON-WET CANVAS
# =============================================================================

class OilCanvas:
    def __init__(self, width: int = 1120, height: int = 640, seed: int = 42):
        self.width = int(width)
        self.height = int(height)
        self.rng = np.random.default_rng(seed)

        self.color = np.full((self.height, self.width, 3), [0.95, 0.94, 0.90], dtype=np.float32)
        self.wetness = np.zeros((self.height, self.width), dtype=np.float32)

        yy, xx = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        weave_x = 0.5 + 0.5 * np.sin(xx * (2.0 * np.pi / 4.2))
        weave_y = 0.5 + 0.5 * np.sin(yy * (2.0 * np.pi / 4.2))
        fine_noise = self.rng.uniform(0.0, 1.0, (self.height, self.width)).astype(np.float32)
        self.linen_tooth = np.clip(0.50 * (weave_x * 0.55 + weave_y * 0.45) + 0.50 * fine_noise, 0.0, 1.0)
        self.height_map = self.linen_tooth * 0.14

        n1 = cv2.GaussianBlur(
            self.rng.uniform(0.0, 1.0, (self.height // 3 + 1, self.width // 3 + 1)).astype(np.float32),
            (0, 0), 1.3
        )
        n1 = cv2.resize(n1, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        n2 = cv2.GaussianBlur(
            self.rng.uniform(0.0, 1.0, (self.height // 8 + 1, self.width // 8 + 1)).astype(np.float32),
            (0, 0), 1.6
        )
        n2 = cv2.resize(n2, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        ridge_tex = 0.5 + 0.5 * np.sin((xx * 0.14 - yy * 0.11) + n2 * 6.0)
        raw_bf = 0.45 * self.linen_tooth + 0.30 * n1 + 0.25 * ridge_tex
        self.break_field = np.clip((raw_bf - 0.5) * 1.45 + 0.5, 0.0, 1.0).astype(np.float32)

        self.light_dir = np.array([-0.55, -0.62, 0.56], dtype=np.float32)
        self.light_dir /= np.linalg.norm(self.light_dir)

        self._lit_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._lit_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.refresh_lit_region(0, 0, self.width, self.height)

    def apply_liquid_white_base(self, amount: float = 0.88):
        lw = np.array([0.975, 0.968, 0.942], dtype=np.float32)
        self.color = self.color * (1.0 - 0.65 * amount) + lw * (0.65 * amount)
        self.wetness = np.clip(self.wetness + 0.85 * amount, 0.0, 1.0)
        self.height_map = self.height_map + 0.03 * amount
        self.refresh_lit_region(0, 0, self.width, self.height)

    def refresh_lit_region(self, x0: int, y0: int, x1: int, y1: int):
        px0 = max(0, x0 - 2)
        py0 = max(0, y0 - 2)
        px1 = min(self.width, x1 + 2)
        py1 = min(self.height, y1 + 2)
        if px1 <= px0 or py1 <= py0:
            return

        h_patch = self.height_map[py0:py1, px0:px1]
        c_patch = self.color[py0:py1, px0:px1]

        gy, gx = np.gradient(h_patch)
        strength = 1.65
        nx = -gx * strength
        ny = -gy * strength
        nz = np.ones_like(nx)
        inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)

        ndotl = (nx * self.light_dir[0] + ny * self.light_dir[1] + nz * self.light_dir[2]) * inv_norm
        base_ndotl = self.light_dir[2]
        relief = np.clip(1.0 + 0.34 * (ndotl - base_ndotl), 0.78, 1.24)[..., None]
        spec = np.clip((ndotl - 0.82) * 3.2, 0.0, 0.10)[..., None] * np.clip(h_patch[..., None], 0.0, 1.0)

        lit_f = np.clip(c_patch * relief + spec, 0.0, 1.0)
        thin = np.clip(1.0 - h_patch * 0.85, 0.0, 0.45)[..., None]
        tooth_mod = 1.0 - 0.055 * thin * (1.0 - self.linen_tooth[py0:py1, px0:px1, None])
        lit_u8 = np.clip(lit_f * tooth_mod * 255.0, 0.0, 255.0).astype(np.uint8)

        self._lit_rgb[py0:py1, px0:px1] = lit_u8
        self._lit_bgr[py0:py1, px0:px1] = lit_u8[:, :, ::-1]

    def get_lit_image_rgb(self) -> np.ndarray:
        return self._lit_rgb

    def get_lit_image_bgr(self) -> np.ndarray:
        return self._lit_bgr

    def pull_vertical_reflection(self, x0: int, y_shore: int, x1: int, y_bottom: int, attenuation: float = 0.88):
        cx0 = max(0, int(x0))
        cx1 = min(self.width, int(x1))
        ys = max(10, int(y_shore))
        yb = min(self.height, int(y_bottom))
        if cx1 <= cx0 or yb <= ys:
            return

        ref_h = yb - ys
        src_top = max(0, ys - int(ref_h * 1.05))
        src_strip = self.color[src_top:ys, cx0:cx1].copy()
        if src_strip.shape[0] < 4:
            return

        flipped = src_strip[::-1, :, :]
        resized = cv2.resize(flipped, (cx1 - cx0, ref_h), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.GaussianBlur(resized, (3, 19), sigmaX=0.6, sigmaY=7.5)

        yy = np.linspace(0.0, 1.0, ref_h, dtype=np.float32)[:, None, None]
        rip = 0.94 + 0.06 * np.sin(yy * 48.0)
        deep_tint = np.array([0.05, 0.16, 0.24], dtype=np.float32)[None, None, :]
        ref_col = blurred * (attenuation - 0.18 * yy) * rip + deep_tint * (0.14 + 0.20 * yy)

        cur = self.color[ys:yb, cx0:cx1]
        blend_w = np.clip(0.84 - 0.14 * yy, 0.55, 0.88)
        self.color[ys:yb, cx0:cx1] = np.clip(cur * (1.0 - blend_w) + ref_col * blend_w, 0.0, 1.0)
        self.wetness[ys:yb, cx0:cx1] = np.clip(self.wetness[ys:yb, cx0:cx1] + 0.35, 0.0, 1.0)
        self.refresh_lit_region(cx0, ys, cx1, yb)

    def deposit_stamp(
        self,
        cx: float,
        cy: float,
        alpha_fp: np.ndarray,
        col_fp: np.ndarray,
        h_fp: np.ndarray,
        opacity: float = 0.72,
        blend_with_wet: float = 0.45,
        smudge_pull: float = 0.0,
        dx_dir: float = 1.0,
        dy_dir: float = 0.0,
        wetness_add: float = 0.55,
        knife_break: bool = False,
        break_threshold: float = 0.45,
        use_km: bool = True,
        pickup_state: np.ndarray | None = None,
        pickup_rate: float = 0.0,
        defer_lighting: bool = False,
    ) -> tuple[int, int, int, int] | None:
        fh, fw = alpha_fp.shape
        x0 = int(round(cx - fw * 0.5))
        y0 = int(round(cy - fh * 0.5))
        x1 = x0 + fw
        y1 = y0 + fh

        cx0 = max(0, x0)
        cy0 = max(0, y0)
        cx1 = min(self.width, x1)
        cy1 = min(self.height, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return None

        sx0, sy0 = cx0 - x0, cy0 - y0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)

        a = alpha_fp[sy0:sy1, sx0:sx1] * float(opacity)
        c_new = col_fp[sy0:sy1, sx0:sx1]
        h_new = h_fp[sy0:sy1, sx0:sx1]

        c_dst = self.color[cy0:cy1, cx0:cx1]
        w_dst = self.wetness[cy0:cy1, cx0:cx1]
        h_dst = self.height_map[cy0:cy1, cx0:cx1]

        if smudge_pull > 0.01:
            sx_off = int(round(-dx_dir * 3.0))
            sy_off = int(round(-dy_dir * 3.0))
            px0 = int(np.clip(cx0 + sx_off, 0, self.width - (cx1 - cx0)))
            py0 = int(np.clip(cy0 + sy_off, 0, self.height - (cy1 - cy0)))
            c_trail = self.color[py0:py0 + (cy1 - cy0), px0:px0 + (cx1 - cx0)]
            sm_w = smudge_pull * w_dst[..., None] * 0.68
            c_base = c_dst * (1.0 - sm_w) + c_trail * sm_w
        else:
            c_base = c_dst

        if knife_break:
            bf = self.break_field[cy0:cy1, cx0:cx1] + h_dst * 0.28
            break_mask = np.clip((bf - break_threshold) * 5.8, 0.0, 1.0)
            eff_alpha = a * break_mask
        else:
            wet_resist = 1.0 - 0.36 * blend_with_wet * w_dst
            eff_alpha = a * np.clip(wet_resist, 0.25, 1.0)

        eff_alpha3 = np.clip(eff_alpha, 0.0, 1.0)[..., None]
        wet_mix_t = np.clip(eff_alpha * (1.0 - 0.48 * blend_with_wet * w_dst), 0.0, 1.0)[..., None]

        if use_km:
            mixed = _fast_km_mix(c_base, c_new, wet_mix_t)
        else:
            mixed = c_base * (1.0 - wet_mix_t) + c_new * wet_mix_t

        self.color[cy0:cy1, cx0:cx1] = c_base * (1.0 - eff_alpha3) + mixed * eff_alpha3
        self.height_map[cy0:cy1, cx0:cx1] = (
            h_dst * (1.0 - 0.25 * eff_alpha)
            + np.maximum(h_dst, h_new) * (0.25 * eff_alpha)
            + h_new * eff_alpha * 0.35
        )
        self.wetness[cy0:cy1, cx0:cx1] = np.clip(w_dst + eff_alpha * wetness_add, 0.0, 1.0)

        if pickup_state is not None and pickup_rate > 0.01:
            mean_c = c_dst.mean(axis=(0, 1))
            pickup_state[:] = pickup_state * (1.0 - 0.08 * pickup_rate) + mean_c * (0.08 * pickup_rate)

        if not defer_lighting:
            self.refresh_lit_region(cx0, cy0, cx1, cy1)
        return (cx0, cy0, cx1, cy1)


# =============================================================================
# 3. PROCEDURAL BRUSHES & STROKE INTERPOLATION
# =============================================================================

@dataclass
class StrokeCommand:
    stage_id: int
    stage_name: str
    technique_note: str
    tool_type: str
    points: np.ndarray
    angles: np.ndarray
    pressures: np.ndarray
    color_primary: tuple
    color_secondary: tuple
    duration_sec: float = 0.8
    params: dict = field(default_factory=dict)


class FootprintLibrary:
    def __init__(self, seed: int = 123):
        self.rng = np.random.default_rng(seed)
        self._base_patterns = {}
        self._rotated_cache = {}

    def _get_bristle_noise(
        self, key: tuple, nw: int, nh: int, n_fibers: int, splay: float = 0.0, arch: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        cache_key = (key, nw, nh, n_fibers, round(splay, 2), round(arch, 2))
        if cache_key in self._base_patterns:
            return self._base_patterns[cache_key]

        yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
        ux = (xx / max(1, nw - 1)) * 2.0 - 1.0
        uy = (yy / max(1, nh - 1)) * 2.0 - 1.0
        uy_curved = uy - arch * (ux * ux)

        fiber_x = np.linspace(-0.96, 0.96, n_fibers, dtype=np.float32)
        fiber_w = self.rng.uniform(0.015, 0.055, size=n_fibers).astype(np.float32)
        fiber_amp = self.rng.uniform(0.45, 1.0, size=n_fibers).astype(np.float32)
        fiber_len = self.rng.uniform(0.65, 1.0, size=n_fibers).astype(np.float32)
        fiber_tint = self.rng.uniform(0.0, 1.0, size=n_fibers).astype(np.float32)

        dx = ux[:, :, None] - fiber_x[None, None, :]
        dx = dx / (1.0 + splay * np.abs(uy_curved[:, :, None]))
        strand = np.exp(-0.5 * (dx / fiber_w[None, None, :]) ** 2) * fiber_amp[None, None, :]
        len_env = np.exp(-1.35 * (uy_curved[:, :, None] / fiber_len[None, None, :]) ** 2)
        strand *= len_env

        alpha = np.clip(np.max(strand, axis=2) * 1.05, 0.0, 1.0)
        edge_taper = np.clip(1.0 - (np.abs(ux) ** 4.0), 0.0, 1.0)
        alpha *= edge_taper

        streak_num = np.sum(strand * fiber_tint[None, None, :], axis=2)
        streak_den = np.sum(strand, axis=2) + 1e-6
        streak = np.clip(streak_num / streak_den, 0.0, 1.0)

        self._base_patterns[cache_key] = (alpha.astype(np.float32), streak.astype(np.float32))
        return self._base_patterns[cache_key]

    def _get_rotated_geometry(
        self, tool_type: str, size: float, angle: float, pressure: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_q = round(float(np.clip(pressure, 0.15, 1.4)) * 8.0) / 8.0
        sz_q = max(4, int(round(size / 2.0) * 2))
        ang_deg_q = int(round(np.degrees(angle) / 4.0) * 4) % 360

        gkey = (tool_type, sz_q, ang_deg_q, p_q)
        if gkey in self._rotated_cache:
            return self._rotated_cache[gkey]

        p = p_q
        s = float(sz_q)
        if tool_type == "two_inch":
            w = max(24, int(round(s * (0.9 + 0.18 * p))))
            h = max(14, int(round(s * 0.48 * (0.7 + 0.35 * p))))
            alpha0, streak0 = self._get_bristle_noise(("2in", 0), w, h, n_fibers=38, splay=0.12, arch=0.04)
            impasto_scale = 0.24 * p
        elif tool_type == "one_inch":
            w = max(16, int(round(s * (0.88 + 0.15 * p))))
            h = max(10, int(round(s * 0.42 * (0.75 + 0.3 * p))))
            alpha0, streak0 = self._get_bristle_noise(("1in", 0), w, h, n_fibers=28, splay=0.14, arch=0.06)
            impasto_scale = 0.28 * p
        elif tool_type == "fan":
            w = max(18, int(round(s * (0.85 + 0.22 * p))))
            h = max(10, int(round(s * 0.42 * (0.6 + 0.45 * p))))
            alpha0, streak0 = self._get_bristle_noise(("fan", 0), w, h, n_fibers=18, splay=0.55, arch=0.50)
            impasto_scale = 0.38 * p
        elif tool_type == "filbert":
            w = max(10, int(round(s * (0.90 + 0.2 * p))))
            h = max(8, int(round(s * 0.72 * (0.82 + 0.2 * p))))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            ux = (xx / max(1, w - 1)) * 2.0 - 1.0
            uy = (yy / max(1, h - 1)) * 2.0 - 1.0
            r2 = ux * ux + uy * uy
            alpha_base = np.clip(1.0 - r2, 0.0, 1.0) ** 0.85
            tex = cv2.GaussianBlur(self.rng.uniform(0.65, 1.0, (h, w)).astype(np.float32), (0, 0), 1.4)
            alpha0 = np.clip(alpha_base * tex, 0.0, 1.0)
            streak0 = cv2.GaussianBlur(self.rng.uniform(0.0, 1.0, (h, w)).astype(np.float32), (0, 0), 2.2)
            impasto_scale = 0.36 * p
        elif tool_type == "knife":
            w = max(14, int(round(s * (0.9 + 0.15 * p))))
            h = max(9, int(round(s * 0.34)))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            ux = (xx / max(1, w - 1)) * 2.0 - 1.0
            uy = (yy / max(1, h - 1)) * 2.0 - 1.0
            edge_mask = np.exp(-3.2 * (uy + 0.1) ** 2)
            tip_taper = np.clip(1.0 - np.abs(ux) ** 3.2, 0.0, 1.0)
            streak0 = np.clip(0.35 + 0.35 * np.sin(ux * 2.4) + 0.2 * uy, 0.0, 1.0)
            alpha0 = edge_mask * tip_taper
            impasto_scale = 0.95 * p
        elif tool_type == "liner":
            d = max(5, int(round(s * (0.8 + 0.25 * p))))
            yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
            ux = (xx / max(1, d - 1)) * 2.0 - 1.0
            uy = (yy / max(1, d - 1)) * 2.0 - 1.0
            alpha0 = np.clip(1.0 - (ux * ux + uy * uy), 0.0, 1.0) ** 1.3
            streak0 = np.full((d, d), 0.28, dtype=np.float32)
            impasto_scale = 0.08 * p
        else:
            return self._get_rotated_geometry("one_inch", size, angle, pressure)

        deg = float(-ang_deg_q)
        diag = int(np.ceil(np.hypot(alpha0.shape[1], alpha0.shape[0]))) + 2
        pad_x = (diag - alpha0.shape[1]) // 2
        pad_y = (diag - alpha0.shape[0]) // 2

        alpha_pad = cv2.copyMakeBorder(
            alpha0, pad_y, diag - alpha0.shape[0] - pad_y,
            pad_x, diag - alpha0.shape[1] - pad_x, cv2.BORDER_CONSTANT, value=0
        )
        streak_pad = cv2.copyMakeBorder(
            streak0, pad_y, diag - streak0.shape[0] - pad_y,
            pad_x, diag - streak0.shape[1] - pad_x, cv2.BORDER_REPLICATE
        )

        M = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), deg, 1.0)
        alpha_r = cv2.warpAffine(alpha_pad, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0.0)
        streak_r = cv2.warpAffine(streak_pad, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        nz = np.where(alpha_r > 0.015)
        if len(nz[0]) == 0:
            res = (alpha_r[:3, :3], streak_r[:3, :3], alpha_r[:3, :3] * impasto_scale)
        else:
            y_min, y_max = int(nz[0].min()), int(nz[0].max()) + 1
            x_min, x_max = int(nz[1].min()), int(nz[1].max()) + 1
            a_trim = np.ascontiguousarray(np.clip(alpha_r[y_min:y_max, x_min:x_max], 0.0, 1.0), dtype=np.float32)
            s_trim = np.ascontiguousarray(np.clip(streak_r[y_min:y_max, x_min:x_max], 0.0, 1.0), dtype=np.float32)
            h_trim = np.ascontiguousarray(a_trim * impasto_scale, dtype=np.float32)
            res = (a_trim, s_trim, h_trim)

        if len(self._rotated_cache) > 4000:
            self._rotated_cache.clear()
        self._rotated_cache[gkey] = res
        return res

    def build_stamp(
        self,
        tool_type: str,
        size: float,
        angle: float,
        pressure: float,
        c_primary: np.ndarray,
        c_secondary: np.ndarray,
        marbled_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        alpha_r, streak_r, h_r = self._get_rotated_geometry(tool_type, size, angle, pressure)
        phase_shift = 0.14 * float(np.sin(marbled_phase * 2.1))
        mix_t = np.clip(streak_r * 0.72 + phase_shift, 0.0, 1.0)[..., None]
        col_r = c_primary * (1.0 - mix_t) + c_secondary * mix_t
        return alpha_r, col_r.astype(np.float32), h_r


class PaintEngine:
    def __init__(self, canvas: OilCanvas, seed: int = 777):
        self.canvas = canvas
        self.footprints = FootprintLibrary(seed=seed)

    @staticmethod
    def resample_stroke(cmd: StrokeCommand, step_px: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(cmd.points, dtype=np.float32)
        if len(pts) <= 1:
            return pts, np.asarray(cmd.angles, dtype=np.float32), np.asarray(cmd.pressures, dtype=np.float32)

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(cum_len[-1])
        if total_len < 1.0:
            return pts[:1], cmd.angles[:1], cmd.pressures[:1]

        n_steps = max(2, int(np.ceil(total_len / max(1.0, step_px))))
        s_grid = np.linspace(0.0, total_len, n_steps, dtype=np.float32)
        rx = np.interp(s_grid, cum_len, pts[:, 0])
        ry = np.interp(s_grid, cum_len, pts[:, 1])

        ang = np.unwrap(np.asarray(cmd.angles, dtype=np.float32))
        r_ang = np.interp(s_grid, cum_len, ang)
        r_pres = np.interp(s_grid, cum_len, np.asarray(cmd.pressures, dtype=np.float32))
        return np.stack([rx, ry], axis=1), r_ang, r_pres

    def execute_command_full(self, cmd: StrokeCommand, defer_lighting: bool = False) -> tuple[int, int, int, int] | None:
        if cmd.tool_type == "liquid_white":
            self.canvas.apply_liquid_white_base(cmd.params.get("amount", 0.85))
            return (0, 0, self.canvas.width, self.canvas.height)
        if cmd.tool_type == "water_pull":
            p = cmd.params
            self.canvas.pull_vertical_reflection(
                p["x0"], p["y_shore"], p["x1"], p["y_bottom"],
                attenuation=p.get("attenuation", 0.88)
            )
            return (p["x0"], p["y_shore"], p["x1"], p["y_bottom"])

        step_px = cmd.params.get("step_px", 5.0 if cmd.tool_type != "liner" else 1.5)
        pts, angs, press = self.resample_stroke(cmd, step_px=step_px)
        box = self.execute_subrange(cmd, pts, angs, press, 0, len(pts), defer_lighting=True)
        if not defer_lighting and box is not None:
            self.canvas.refresh_lit_region(*box)
        return box

    def execute_subrange(
        self,
        cmd: StrokeCommand,
        pts: np.ndarray,
        angs: np.ndarray,
        press: np.ndarray,
        i_start: int,
        i_end: int,
        pickup_state: np.ndarray | None = None,
        defer_lighting: bool = False,
    ) -> tuple[int, int, int, int] | None:
        p = cmd.params
        size = float(p.get("size", 42.0))
        base_opacity = float(p.get("opacity", 0.72))
        smudge_pull = float(p.get("smudge_pull", 0.0))
        blend_with_wet = float(p.get("blend_with_wet", 0.45))
        wetness_add = float(p.get("wetness_add", 0.55))
        knife_break = bool(p.get("knife_break", False))
        break_thresh = float(p.get("break_threshold", 0.46))
        use_km = bool(p.get("use_km", True))
        deplete = float(p.get("deplete", 0.15))
        pickup_rate = float(p.get("pickup_rate", 0.0))

        c1 = np.array(cmd.color_primary, dtype=np.float32)
        c2 = np.array(cmd.color_secondary, dtype=np.float32)
        if pickup_state is None:
            pickup_state = c1.copy()

        n_tot = max(1, len(pts) - 1)
        union_box = None

        for i in range(i_start, i_end):
            t_prog = i / n_tot
            eff_op = base_opacity * (1.0 - deplete * t_prog)
            eff_c1 = c1 * (1.0 - pickup_rate * 0.55) + pickup_state * (pickup_rate * 0.55)

            if i > 0:
                dx = float(pts[i, 0] - pts[i - 1, 0])
                dy = float(pts[i, 1] - pts[i - 1, 1])
                norm = np.hypot(dx, dy) + 1e-6
                dx_dir, dy_dir = dx / norm, dy / norm
            else:
                dx_dir, dy_dir = float(np.cos(angs[i])), float(np.sin(angs[i]))

            alpha_fp, col_fp, h_fp = self.footprints.build_stamp(
                cmd.tool_type,
                size,
                float(angs[i]),
                float(press[i]),
                eff_c1,
                c2,
                marbled_phase=float(i) * 0.23 + float(p.get("phase", 0.0)),
            )

            box = self.canvas.deposit_stamp(
                float(pts[i, 0]),
                float(pts[i, 1]),
                alpha_fp,
                col_fp,
                h_fp,
                opacity=eff_op,
                blend_with_wet=blend_with_wet,
                smudge_pull=smudge_pull,
                dx_dir=dx_dir,
                dy_dir=dy_dir,
                wetness_add=wetness_add,
                knife_break=knife_break,
                break_threshold=break_thresh,
                use_km=use_km,
                pickup_state=pickup_state,
                pickup_rate=pickup_rate,
                defer_lighting=True,
            )
            if box is not None:
                if union_box is None:
                    union_box = box
                else:
                    union_box = (
                        min(union_box[0], box[0]),
                        min(union_box[1], box[1]),
                        max(union_box[2], box[2]),
                        max(union_box[3], box[3]),
                    )
        if not defer_lighting and union_box is not None:
            self.canvas.refresh_lit_region(*union_box)
        return union_box


# =============================================================================
# 4. ATMOSPHERE & SCENE SUITES (STAGES 1 - 10)
# =============================================================================

class SkyAndCloudsSuite:
    def __init__(self, width: int, height: int, seed: int = 10):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_liquid_white_stage(self, stage_id: int = 1, stage_name: str = "Stage 1: Canvas Prep & Liquid White") -> list[StrokeCommand]:
        cmds = []
        lw = tuple(PALETTE["liquid_white"].arr)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Coating raw linen with thin Liquid White medium",
            "liquid_white", np.array([[self.w * 0.5, self.h * 0.5]], dtype=np.float32),
            np.array([0.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
            lw, lw, duration_sec=1.5, params={"amount": 0.90}
        ))
        for ri, y in enumerate(np.linspace(58, self.h - 58, 7)):
            x_seq = [30, self.w - 30] if ri % 2 == 0 else [self.w - 30, 30]
            pts = np.array([[x_seq[0], y], [x_seq[1], y + self.rng.uniform(-10, 10)]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Even criss-cross Liquid White coat",
                "two_inch", pts, np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.75, 0.75], dtype=np.float32), lw, lw, duration_sec=2.4,
                params={"size": 102, "opacity": 0.16, "smudge_pull": 0.35, "step_px": 22.0}
            ))
        for ci, x in enumerate(np.linspace(90, self.w - 90, 6)):
            y_seq = [30, self.h - 30] if ci % 2 == 0 else [self.h - 30, 30]
            pts = np.array([[x, y_seq[0]], [x, y_seq[1]]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Smoothing primer tooth",
                "two_inch", pts, np.array([0.0, 0.0], dtype=np.float32),
                np.array([0.65, 0.65], dtype=np.float32), lw, lw, duration_sec=2.0,
                params={"size": 98, "opacity": 0.10, "smudge_pull": 0.4, "step_px": 22.0}
            ))
        return cmds

    def build_alpenglow_sky_stage(
        self, sky_bottom: int = 374, sun_x: float = 280.0, sun_y: float = 232.0,
        stage_id: int = 2, stage_name: str = "Stage 2: Golden Alpenglow Sky & Sunlit Clouds"
    ) -> list[StrokeCommand]:
        cmds = []
        lw = tuple(PALETTE["liquid_white"].arr)

        c_zenith = tuple(mix_pigments(("prussian_blue", 0.58), ("phthalo_blue", 0.28), ("titanium_white", 0.14)))
        c_mid = tuple(mix_pigments(("phthalo_blue", 0.22), ("lavender_mist", 0.35), ("titanium_white", 0.43)))
        c_peach = tuple(mix_pigments(("titanium_white", 0.44), ("yellow_ochre", 0.30), ("bright_red", 0.18), ("alizarin_crimson", 0.08)))
        c_gold = tuple(mix_pigments(("titanium_white", 0.54), ("cadmium_yellow", 0.28), ("indian_yellow", 0.18)))

        for y in np.linspace(12, sky_bottom - 10, 14):
            frac = y / float(sky_bottom)
            if frac < 0.30:
                col_a, col_b = c_zenith, c_mid
            elif frac < 0.60:
                col_a, col_b = c_mid, c_peach
            else:
                col_a, col_b = c_peach, c_gold
            xs = np.linspace(-25, self.w + 25, 11)
            if int(y) % 2 == 1:
                xs = xs[::-1]
            pts = np.stack([xs, y + self.rng.uniform(-11, 11, size=len(xs))], axis=1).astype(np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Sweeping silky twilight sky tones",
                "two_inch", pts, np.full(len(pts), np.pi * 0.5, dtype=np.float32),
                np.full(len(pts), 0.80, dtype=np.float32),
                col_a, col_b, duration_sec=0.90,
                params={"size": 92, "opacity": 0.48, "smudge_pull": 0.68, "pickup_rate": 0.25, "step_px": 18.0}
            ))

        for r_ring, op in [(185, 0.42), (125, 0.52), (70, 0.65)]:
            pts = []
            for a in np.linspace(0, 2 * np.pi, 11, endpoint=False):
                pts.append([sun_x + r_ring * 0.90 * np.cos(a), sun_y + r_ring * 0.62 * np.sin(a)])
            pts.append(pts[0])
            pts_arr = np.array(pts, dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Soft golden sunset glow",
                "two_inch", pts_arr, np.full(len(pts_arr), np.pi * 0.5, dtype=np.float32),
                np.full(len(pts_arr), 0.72, dtype=np.float32),
                c_gold, tuple(PALETTE["titanium_white"].arr), duration_sec=2.1,
                params={"size": 94, "opacity": op, "smudge_pull": 0.65, "step_px": 16.0}
            ))

        for _ in range(130):
            xc = self.rng.uniform(20, self.w - 20)
            yc = self.rng.uniform(14, sky_bottom - 18)
            frac = yc / float(sky_bottom)
            if frac < 0.30:
                col_base, col_sec = c_zenith, c_mid
            elif frac < 0.60:
                col_base, col_sec = c_mid, c_peach
            else:
                col_base, col_sec = c_peach, c_gold
            d_sun = np.hypot((xc - sun_x) * 0.80, (yc - sun_y) * 1.35)
            if d_sun < 250 and frac > 0.30:
                w_g = np.clip(1.0 - d_sun / 250.0, 0.0, 0.88)
                col_use = tuple(np.array(col_base) * (1 - w_g) + np.array(c_gold) * w_g)
            else:
                col_use = col_base

            for sgn in (1, -1):
                ang = np.pi * 0.5 + sgn * self.rng.uniform(0.30, 0.55)
                dx = self.rng.uniform(42, 68)
                dy = self.rng.uniform(18, 32) * sgn
                pts = np.array([[xc - dx, yc - dy], [xc + dx, yc + dy]], dtype=np.float32)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "2-Inch Brush · Wet-on-wet sky X-strokes",
                    "two_inch", pts, np.array([ang, ang], dtype=np.float32),
                    np.array([0.82, 0.78], dtype=np.float32),
                    col_use, col_sec, duration_sec=0.14,
                    params={"size": 94, "opacity": 0.26, "smudge_pull": 0.70, "pickup_rate": 0.34, "step_px": 16.0}
                ))

        for ri, y in enumerate(np.linspace(16, sky_bottom - 16, 11)):
            xs = [-25, self.w + 25] if ri % 2 == 0 else [self.w + 25, -25]
            pts = np.array([[xs[0], y], [self.w * 0.5, y + self.rng.uniform(-9, 9)], [xs[1], y + self.rng.uniform(-6, 6)]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Feathering sky into creamy mist",
                "two_inch", pts, np.full(3, np.pi * 0.5, dtype=np.float32),
                np.full(3, 0.55, dtype=np.float32),
                lw, c_mid, duration_sec=0.95,
                params={"size": 106, "opacity": 0.03, "smudge_pull": 0.88, "pickup_rate": 0.55, "step_px": 18.0}
            ))

        c_cloud_top = tuple(mix_pigments(("titanium_white", 0.84), ("cadmium_yellow", 0.10), ("bright_red", 0.06)))
        c_cloud_mid = tuple(mix_pigments(("titanium_white", 0.56), ("lavender_mist", 0.28), ("alizarin_crimson", 0.16)))
        c_cloud_shad = tuple(mix_pigments(("lavender_mist", 0.55), ("prussian_blue", 0.25), ("titanium_white", 0.20)))

        cloud_banks = [
            (795, 102, 265, 1.15),
            (968, 138, 190, 0.82),
            (152, 112, 185, 0.88),
            (580, 68,  160, 0.68),
        ]
        for cx, cy, cw, hsc in cloud_banks:
            n_lobes = 8
            lobe_xs = np.linspace(cx - cw * 0.44, cx + cw * 0.44, n_lobes) + self.rng.uniform(-16, 16, n_lobes)
            for lx in lobe_xs:
                ly = cy + self.rng.uniform(4, 16) * hsc
                sz = self.rng.uniform(34, 54) * hsc
                pts = np.array([[lx - 18, ly + 4], [lx, ly - 5], [lx + 18, ly + 3]], dtype=np.float32)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Filbert Brush · Soft lavender cloud shadows",
                    "filbert", pts, np.array([-0.15, 0.0, 0.15], dtype=np.float32),
                    np.array([0.7, 0.8, 0.65], dtype=np.float32),
                    c_cloud_shad, c_cloud_mid, duration_sec=0.35,
                    params={"size": sz, "opacity": 0.34, "smudge_pull": 0.58, "step_px": 7.0}
                ))
            for idx, lx in enumerate(lobe_xs):
                u = (idx / max(1, n_lobes - 1)) * 2.0 - 1.0
                dome = max(0.0, 1.0 - (u + 0.15) ** 2) * 26.0 * hsc
                ly = cy - dome + self.rng.uniform(-6, 5)
                sz = (24.0 + 28.0 * max(0.2, 1.0 - abs(u))) * hsc
                pts = np.array([
                    [lx - sz * 0.35, ly + 5],
                    [lx - sz * 0.1, ly - 8],
                    [lx + sz * 0.2, ly - 4],
                    [lx + sz * 0.35, ly + 4],
                ], dtype=np.float32)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Fan Brush · Rolling golden-cream cloud tops",
                    "fan", pts, np.array([-0.3, -0.1, 0.15, 0.3], dtype=np.float32),
                    np.array([0.8, 1.0, 0.85, 0.7], dtype=np.float32),
                    c_cloud_top, c_cloud_mid, duration_sec=0.40,
                    params={"size": sz, "opacity": 0.58, "smudge_pull": 0.42, "step_px": 6.0}
                ))
            for pass_y in [cy + 12 * hsc, cy + 18 * hsc]:
                pts_b = np.array([[cx - cw * 0.58, pass_y], [cx + cw * 0.58, pass_y - 2]], dtype=np.float32)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "2-Inch Brush · Fluffing cloud bases into misty sky",
                    "two_inch", pts_b, np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                    np.array([0.48, 0.48], dtype=np.float32),
                    lw, c_cloud_mid, duration_sec=0.95,
                    params={"size": 62, "opacity": 0.05, "smudge_pull": 0.85, "pickup_rate": 0.50, "step_px": 10.0}
                ))
        return cmds


class AlpineMountainSuite:
    def __init__(self, width: int, height: int, seed: int = 20):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def _build_asymmetric_ridge(
        self, x_start: float, x_end: float, peak_specs: list[tuple[float, float, float, float]],
        base_y: float, n_pts: int = 180, roughness: float = 5.0
    ) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(x_start, x_end, n_pts, dtype=np.float32)
        ys = np.full_like(xs, base_y)
        for px, py, ls, rs in peak_specs:
            d = np.where(xs < px, (px - xs) * ls, (xs - px) * rs)
            ys = np.minimum(ys, py + d)
        jitter = self.rng.normal(0.0, roughness, size=n_pts).astype(np.float32)
        jitter = np.convolve(jitter, [0.22, 0.56, 0.22], mode="same")
        ys = np.clip(ys + jitter, 32.0, base_y)
        ys[0] = base_y
        ys[-1] = base_y
        return xs, ys

    def _fill_silhouette_smooth(
        self, cmds: list[StrokeCommand], stage_id: int, stage_name: str, note: str,
        rx: np.ndarray, ry: np.ndarray, y_top: float, base_y: float,
        c1: tuple, c2: tuple, opacity: float, blend_wet: float, brush_size: float = 34.0
    ):
        for y_scan in np.linspace(y_top, base_y - 4, int((base_y - y_top) / 4.2) + 6):
            inside = ry <= y_scan
            if not np.any(inside):
                continue
            padded = np.concatenate([[False], inside, [False]])
            starts = np.where(~padded[:-1] & padded[1:])[0]
            ends = np.where(padded[:-1] & ~padded[1:])[0] - 1
            for s_i, e_i in zip(starts, ends):
                x0, x1 = float(rx[s_i]), float(rx[e_i])
                if x1 - x0 < 8:
                    continue
                pts = np.array([[x0 + 4, y_scan], [0.5 * (x0 + x1), y_scan + 1.5], [x1 - 4, y_scan]], dtype=np.float32)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, note,
                    "one_inch", pts, np.full(3, np.pi * 0.5, dtype=np.float32),
                    np.full(3, 0.92, dtype=np.float32),
                    c1, c2, duration_sec=0.09,
                    params={"size": brush_size, "opacity": opacity, "smudge_pull": 0.42, "blend_with_wet": blend_wet, "step_px": 5.0}
                ))

    def build_distant_range_stage(self, base_y: float = 352.0, stage_id: int = 3, stage_name: str = "Stage 3: Distant Alpine Range & Valley Mist") -> list[StrokeCommand]:
        cmds = []
        c_dist_dark = tuple(mix_pigments(("lavender_mist", 0.38), ("phthalo_blue", 0.38), ("titanium_white", 0.24)))
        c_dist_light = tuple(mix_pigments(("titanium_white", 0.68), ("lavender_mist", 0.20), ("yellow_ochre", 0.12)))
        c_mist = tuple(mix_pigments(("titanium_white", 0.78), ("lavender_mist", 0.22)))

        peaks = [
            (115, 206, 0.78, 0.65), (255, 184, 0.72, 0.84),
            (765, 212, 0.80, 0.66), (905, 176, 0.74, 0.88), (1045, 218, 0.76, 0.72)
        ]
        rx, ry = self._build_asymmetric_ridge(10, self.w - 10, peaks, base_y, n_pts=140, roughness=3.8)

        ridge_pts = np.stack([rx[::2], ry[::2]], axis=1).astype(np.float32)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Palette Knife · Sketching distant alpine skyline",
            "liner", ridge_pts, np.zeros(len(ridge_pts), dtype=np.float32),
            np.full(len(ridge_pts), 0.75, dtype=np.float32),
            c_dist_dark, c_mist, duration_sec=1.1,
            params={"size": 9.0, "opacity": 0.76, "step_px": 4.5, "blend_with_wet": 0.32}
        ))

        self._fill_silhouette_smooth(
            cmds, stage_id, stage_name, "1-Inch Brush · Soft distant mountain atmosphere",
            rx, ry, 182.0, base_y, c_dist_dark, c_mist, opacity=0.68, blend_wet=0.35, brush_size=34.0
        )

        for px, py, _, _ in peaks:
            for k in range(8):
                t = k / 7.0
                sx = px - t * 20
                sy = py + t * 55 + 2
                ex = max(18.0, sx - (48 + (1.0 - t) * 26))
                ey = min(base_y - 10, sy + 52)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Palette Knife · Distant peak alpenglow gleam",
                    "knife", np.array([[sx, sy], [ex, ey]], dtype=np.float32),
                    np.array([-0.50, -0.25], dtype=np.float32),
                    np.array([0.80, 0.55], dtype=np.float32),
                    c_dist_light, c_dist_dark, duration_sec=0.28,
                    params={"size": 34, "opacity": 0.66, "knife_break": True, "break_threshold": 0.42, "step_px": 4.0}
                ))

        for row_y in [base_y - 16, base_y - 7, base_y + 1]:
            xs = np.linspace(15, self.w - 15, 14)
            ys = row_y + self.rng.uniform(-4, 4, size=len(xs))
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Swirling valley mist haze",
                "two_inch", pts, np.full(len(pts), np.pi * 0.5, dtype=np.float32),
                np.full(len(pts), 0.65, dtype=np.float32),
                c_mist, tuple(PALETTE["liquid_white"].arr), duration_sec=1.3,
                params={"size": 52, "opacity": 0.24, "smudge_pull": 0.78, "pickup_rate": 0.40, "step_px": 10.0}
            ))
        return cmds

    def build_hero_massif_stage(self, base_y: float = 362.0, stage_id: int = 4, stage_name: str = "Stage 4: Towering Hero Massif & Palette-Knife Snow Breaks") -> list[StrokeCommand]:
        cmds = []
        c_mtn_dark = tuple(mix_pigments(("prussian_blue", 0.42), ("van_dyke_brown", 0.33), ("alizarin_crimson", 0.25)))
        c_mtn_mid = tuple(mix_pigments(("van_dyke_brown", 0.42), ("prussian_blue", 0.34), ("dark_sienna", 0.24)))
        c_snow_warm = tuple(mix_pigments(("titanium_white", 0.85), ("yellow_ochre", 0.10), ("bright_red", 0.05)))
        c_snow_bright = tuple(mix_pigments(("titanium_white", 0.94), ("cadmium_yellow", 0.04), ("bright_red", 0.02)))
        c_snow_shad = tuple(mix_pigments(("titanium_white", 0.42), ("phthalo_blue", 0.36), ("lavender_mist", 0.22)))
        c_mist = tuple(mix_pigments(("titanium_white", 0.74), ("lavender_mist", 0.26)))

        peaks = [
            (248, 154, 0.82, 0.64), (342, 198, 0.90, 0.72),
            (455, 76,  0.96, 0.84), (556, 178, 0.78, 0.86),
            (658, 118, 0.88, 0.76), (762, 222, 0.85, 0.92),
        ]
        rx, ry = self._build_asymmetric_ridge(78, 882, peaks, base_y, n_pts=200, roughness=6.2)

        def ridge_y_at(qx: float) -> float:
            return float(np.interp(qx, rx, ry))

        crest_pts = np.stack([rx[::2], ry[::2] + 2.0], axis=1).astype(np.float32)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Palette Knife · Defining crisp jagged mountain skyline",
            "liner", crest_pts, np.zeros(len(crest_pts), dtype=np.float32),
            np.full(len(crest_pts), 0.95, dtype=np.float32),
            c_mtn_dark, c_mtn_mid, duration_sec=1.4,
            params={"size": 10.0, "opacity": 0.96, "step_px": 4.0, "blend_with_wet": 0.10}
        ))

        self._fill_silhouette_smooth(
            cmds, stage_id, stage_name, "1-Inch Brush · Blocking deep alpine granite mass",
            rx, ry, 82.0, base_y, c_mtn_dark, c_mtn_mid, opacity=0.95, blend_wet=0.12, brush_size=36.0
        )

        spine_specs = [
            (248, 100, 355, -10.0, 18),
            (658, 520, 835, +18.0, 20),
            (455, 305, 585, -16.0, 24),
        ]

        for cx, l_end, r_end, spine_dx, n_pulls in spine_specs:
            cy_top = ridge_y_at(cx) + 2.0
            spine_h = (base_y - 28.0) - cy_top

            for k in range(n_pulls):
                t = k / max(1, n_pulls - 1)
                sx_spine = cx + spine_dx * (t ** 1.1) + 7.0 * np.sin(t * 5.0)
                sy_spine = cy_top + t * spine_h
                span_x = (cx - l_end) * (0.52 + 0.38 * (1.0 - t * 0.45)) * self.rng.uniform(0.85, 1.15)
                span_y = span_x * 0.85
                ex = max(92.0, sx_spine - span_x)
                ey = min(base_y - 6.0, sy_spine + span_y)
                xm = 0.5 * (sx_spine + ex) - 10.0
                ym = 0.5 * (sy_spine + ey) - 6.0
                col_snow = c_snow_bright if t < 0.45 else c_snow_warm
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Palette Knife · Pulling sunlit alpenglow snow from ridge spine",
                    "knife", np.array([[sx_spine, sy_spine], [xm, ym], [ex, ey]], dtype=np.float32),
                    np.array([-0.62, -0.40, -0.20], dtype=np.float32),
                    np.array([1.05, 0.90, 0.65], dtype=np.float32),
                    col_snow, c_snow_shad, duration_sec=0.35,
                    params={"size": 46 - 8 * t, "opacity": 0.96, "knife_break": True,
                            "break_threshold": float(0.27 + 0.13 * t + self.rng.uniform(-0.04, 0.04)),
                            "blend_with_wet": 0.06, "step_px": 3.5}
                ))

            for k in range(8):
                t = k / 7.0
                sx = cx - (cx - l_end) * (0.15 + 0.65 * t)
                sy = ridge_y_at(sx) + 2.0
                ex = max(92.0, sx - 55.0)
                ey = min(base_y - 8.0, sy + 65.0)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Palette Knife · Alpenglow snow cornice along left skyline",
                    "knife", np.array([[sx, sy], [ex, ey]], dtype=np.float32),
                    np.array([-0.58, -0.30], dtype=np.float32),
                    np.array([0.98, 0.72], dtype=np.float32),
                    c_snow_bright, c_snow_warm, duration_sec=0.28,
                    params={"size": 36, "opacity": 0.94, "knife_break": True, "break_threshold": 0.28,
                            "blend_with_wet": 0.06, "step_px": 3.5}
                ))

            for k in range(n_pulls):
                t = k / max(1, n_pulls - 1)
                sx_spine = cx + 4.5 + spine_dx * (t ** 1.1) + 7.0 * np.sin(t * 5.0)
                sy_spine = cy_top + 2.0 + t * spine_h
                span_x = (r_end - cx) * (0.52 + 0.38 * (1.0 - t * 0.45)) * self.rng.uniform(0.85, 1.15)
                span_y = span_x * 0.85
                ex = min(856.0, sx_spine + span_x)
                ey = min(base_y - 6.0, sy_spine + span_y)
                xm = 0.5 * (sx_spine + ex) + 10.0
                ym = 0.5 * (sy_spine + ey) - 5.0
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Palette Knife · Pulling glacial blue shadow from ridge spine",
                    "knife", np.array([[sx_spine, sy_spine], [xm, ym], [ex, ey]], dtype=np.float32),
                    np.array([0.62, 0.40, 0.20], dtype=np.float32),
                    np.array([0.96, 0.84, 0.62], dtype=np.float32),
                    c_snow_shad, c_mtn_dark, duration_sec=0.35,
                    params={"size": 44 - 8 * t, "opacity": 0.92, "knife_break": True,
                            "break_threshold": float(0.30 + 0.13 * t + self.rng.uniform(-0.04, 0.04)),
                            "blend_with_wet": 0.08, "step_px": 3.5}
                ))

            for k in range(7):
                t = k / 6.0
                sx = cx + (r_end - cx) * (0.15 + 0.65 * t)
                sy = ridge_y_at(sx) + 2.0
                ex = min(856.0, sx + 55.0)
                ey = min(base_y - 8.0, sy + 65.0)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Palette Knife · Glacial frost along eastern flank",
                    "knife", np.array([[sx, sy], [ex, ey]], dtype=np.float32),
                    np.array([0.55, 0.28], dtype=np.float32),
                    np.array([0.90, 0.65], dtype=np.float32),
                    c_snow_shad, c_mtn_dark, duration_sec=0.28,
                    params={"size": 34, "opacity": 0.88, "knife_break": True, "break_threshold": 0.34,
                            "blend_with_wet": 0.09, "step_px": 3.5}
                ))

        for row_y in [base_y - 16, base_y - 7, base_y + 2]:
            xs = np.linspace(75, 885, 12)
            ys = row_y + self.rng.uniform(-4, 4, size=len(xs))
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Blending mountain foot into soft valley mist",
                "two_inch", pts, np.full(len(pts), np.pi * 0.5, dtype=np.float32),
                np.full(len(pts), 0.68, dtype=np.float32),
                c_mist, tuple(PALETTE["liquid_white"].arr), duration_sec=1.4,
                params={"size": 56, "opacity": 0.26, "smudge_pull": 0.78, "pickup_rate": 0.42, "step_px": 10.0}
            ))
        return cmds


def paint_evergreen_tree(
    tx: float, ty_top: float, tree_h: float, max_half_w: float,
    stage_id: int, stage_name: str, rng: np.random.Generator,
    detail_level: float = 1.0, opacity: float = 0.98,
    sun_on_left: bool = True, duration_scale: float = 1.0
) -> list[StrokeCommand]:
    cmds = []
    c_trunk = tuple(mix_pigments(("van_dyke_brown", 0.72), ("dark_sienna", 0.28)))
    c_dark = tuple(mix_pigments(("midnight_black", 0.34), ("prussian_blue", 0.32), ("sap_green", 0.34)))
    c_mid = tuple(mix_pigments(("sap_green", 0.62), ("phthalo_green", 0.24), ("yellow_ochre", 0.14)))
    c_hi = tuple(mix_pigments(("cadmium_yellow", 0.36), ("sap_green", 0.44), ("yellow_ochre", 0.20)))

    pts_tr = np.array([
        [tx + rng.uniform(-1, 1), ty_top + tree_h * 0.04],
        [tx + rng.uniform(-2, 2), ty_top + tree_h * 0.50],
        [tx + rng.uniform(-2, 2), ty_top + tree_h],
    ], dtype=np.float32)
    cmds.append(StrokeCommand(
        stage_id, stage_name, "Script Liner · Evergreen trunk",
        "liner", pts_tr, np.zeros(3, dtype=np.float32),
        np.array([0.32, 0.72, 1.0], dtype=np.float32),
        c_trunk, tuple(PALETTE["midnight_black"].arr),
        duration_sec=0.36 * duration_scale,
        params={"size": max(2.8, max_half_w * 0.068), "opacity": opacity, "step_px": 3.0}
    ))
    cmds.append(StrokeCommand(
        stage_id, stage_name, "Script Liner · Feathery evergreen crown tip",
        "liner", np.array([[tx, ty_top - 4], [tx, ty_top + tree_h * 0.08]], dtype=np.float32),
        np.zeros(2, dtype=np.float32), np.array([0.28, 0.65], dtype=np.float32),
        c_dark, c_mid, duration_sec=0.14 * duration_scale,
        params={"size": 4.2, "opacity": opacity, "step_px": 2.5}
    ))

    step_y = max(5.6, (tree_h / (32.0 * detail_level)))
    n_tiers = max(10, int(tree_h / step_y))
    for k in range(n_tiers):
        frac = k / max(1, n_tiers - 1)
        y = ty_top + 6.0 + frac * (tree_h - 10.0) + rng.uniform(-2.6, 2.6)
        tier_wave = 0.84 + 0.24 * np.sin(frac * 22.0 + tx * 0.1)
        hw = max(6.0, max_half_w * (0.12 + 0.88 * (frac ** 0.86)) * tier_wave)
        fan_sz = max(14.0, min(46.0, hw * 0.52 + 10.0))

        pts_d = np.array([
            [tx - hw * 0.92, y + 6.5],
            [tx - hw * 0.32, y - 1.5],
            [tx + hw * 0.32, y - 1.5],
            [tx + hw * 0.92, y + 7.5],
        ], dtype=np.float32)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Fan Brush · Deep evergreen shadow boughs",
            "fan", pts_d, np.array([-0.28, -0.06, 0.06, 0.28], dtype=np.float32),
            np.array([0.85, 1.0, 1.0, 0.85], dtype=np.float32),
            c_dark, c_mid, duration_sec=0.08 * duration_scale,
            params={"size": fan_sz, "opacity": opacity, "step_px": max(4.2, fan_sz * 0.24), "blend_with_wet": 0.04}
        ))

        if k % 2 == 0 or frac > 0.25:
            sgn = -1.0 if sun_on_left else 1.0
            pts_h = np.array([
                [tx + sgn * hw * 0.84, y + 3.8],
                [tx + sgn * hw * 0.25, y - 2.2],
                [tx - sgn * hw * 0.12, y - 0.5],
            ], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Fan Brush · Sunlit golden-sage needle tips",
                "fan", pts_h, np.array([-0.25 * sgn, -0.05, 0.10 * sgn], dtype=np.float32),
                np.array([0.75, 0.92, 0.65], dtype=np.float32),
                c_hi, c_mid, duration_sec=0.07 * duration_scale,
                params={"size": fan_sz * 0.86, "opacity": opacity * 0.88, "step_px": max(4.2, fan_sz * 0.25), "blend_with_wet": 0.04}
            ))

    return cmds


class ShorelineAndWaterSuite:
    def __init__(self, width: int, height: int, seed: int = 30):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_shoreline_and_lake_stage(self, shore_y: float = 356.0, stage_id: int = 5, stage_name: str = "Stage 5: Distant Forest & Mirror Emerald Tarn") -> list[StrokeCommand]:
        cmds = []
        c_dist_spruce = tuple(mix_pigments(("prussian_blue", 0.36), ("sap_green", 0.42), ("lavender_mist", 0.22)))
        c_dist_hi = tuple(mix_pigments(("sap_green", 0.48), ("yellow_ochre", 0.26), ("titanium_white", 0.26)))
        c_water_deep = tuple(mix_pigments(("phthalo_blue", 0.46), ("phthalo_green", 0.34), ("prussian_blue", 0.20)))
        c_water_mid = tuple(mix_pigments(("phthalo_green", 0.38), ("phthalo_blue", 0.34), ("titanium_white", 0.28)))
        c_water_gold = tuple(mix_pigments(("titanium_white", 0.45), ("yellow_ochre", 0.35), ("bright_red", 0.20)))
        c_ripple = tuple(mix_pigments(("titanium_white", 0.82), ("lavender_mist", 0.18)))

        for x in np.linspace(25, self.w - 25, 42):
            if 305 < x < 395:
                continue
            th = self.rng.uniform(16, 36)
            pts = np.array([[x - 4, shore_y + 3], [x, shore_y - th * 0.55], [x + 3, shore_y - th]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "1-Inch Brush · Soft hazy distant spruce forest",
                "one_inch", pts, np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.9, 0.7, 0.4], dtype=np.float32),
                c_dist_spruce, c_dist_hi, duration_sec=0.22,
                params={"size": self.rng.uniform(22, 34), "opacity": 0.74, "smudge_pull": 0.25, "step_px": 5.5, "blend_with_wet": 0.32}
            ))
        for x in np.linspace(30, self.w - 30, 20):
            if 305 < x < 395:
                continue
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Shoreline morning mist",
                "two_inch", np.array([[x - 14, shore_y - 2], [x + 14, shore_y - 2]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.45, 0.45], dtype=np.float32),
                tuple(PALETTE["liquid_white"].arr), c_dist_hi, duration_sec=0.20,
                params={"size": 28, "opacity": 0.16, "smudge_pull": 0.65, "step_px": 7.0}
            ))

        for y in np.linspace(shore_y + 10, self.h - 14, 14):
            frac = (y - shore_y) / max(1.0, self.h - shore_y)
            col1 = c_water_mid if frac < 0.45 else c_water_deep
            col2 = c_water_gold if frac < 0.35 else c_water_mid
            xs = [12, self.w - 12] if int(y) % 2 == 0 else [self.w - 12, 12]
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Sweeping emerald-sapphire tarn water",
                "two_inch", np.array([[xs[0], y], [xs[1], y]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.85, 0.85], dtype=np.float32),
                col1, col2, duration_sec=0.55,
                params={"size": 68, "opacity": 0.52 + 0.18 * frac, "smudge_pull": 0.55, "step_px": 14.0}
            ))

        cmds.append(StrokeCommand(
            stage_id, stage_name, "2-Inch Brush · Pulling vertical mountain reflections into lake",
            "water_pull", np.array([[self.w * 0.5, shore_y + 60]], dtype=np.float32),
            np.array([0.0], dtype=np.float32), np.array([1.0], dtype=np.float32),
            c_water_mid, c_water_deep, duration_sec=2.6,
            params={"x0": 0, "y_shore": int(shore_y), "x1": self.w, "y_bottom": self.h, "attenuation": 0.86}
        ))

        for ri, y in enumerate(np.linspace(shore_y + 18, self.h - 18, 12)):
            xs = [10, self.w - 10] if ri % 2 == 0 else [self.w - 10, 10]
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Whisper-light sideways water glaze",
                "two_inch", np.array([[xs[0], y], [xs[1], y]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.38, 0.38], dtype=np.float32),
                tuple(PALETTE["liquid_white"].arr), c_water_mid, duration_sec=0.45,
                params={"size": 58, "opacity": 0.04, "smudge_pull": 0.82, "pickup_rate": 0.50, "step_px": 14.0}
            ))

        for x0 in np.linspace(30, self.w - 120, 10):
            if 280 < x0 < 410:
                continue
            w_l = self.rng.uniform(45, 95)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Far shoreline waterline shimmer",
                "knife", np.array([[x0, shore_y + 2], [x0 + w_l, shore_y + 2]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.7, 0.5], dtype=np.float32),
                c_ripple, c_water_gold, duration_sec=0.22,
                params={"size": 20, "opacity": 0.65, "knife_break": True, "break_threshold": 0.44, "step_px": 3.5}
            ))
        return cmds


class WaterfallGorgeSuite:
    def __init__(self, width: int, height: int, seed: int = 40):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_waterfall_gorge_stage(self, stage_id: int = 6, stage_name: str = "Stage 6: Granite Gorge & Cascading Alpine Waterfall") -> list[StrokeCommand]:
        cmds = []
        c_rock_dark = tuple(mix_pigments(("van_dyke_brown", 0.52), ("prussian_blue", 0.30), ("midnight_black", 0.18)))
        c_rock_moss = tuple(mix_pigments(("sap_green", 0.45), ("yellow_ochre", 0.35), ("van_dyke_brown", 0.20)))
        c_rock_warm = tuple(mix_pigments(("yellow_ochre", 0.50), ("titanium_white", 0.28), ("dark_sienna", 0.22)))
        c_pine = tuple(mix_pigments(("sap_green", 0.52), ("prussian_blue", 0.32), ("midnight_black", 0.16)))
        c_foam_bright = tuple(mix_pigments(("titanium_white", 0.90), ("phthalo_blue", 0.06), ("cadmium_yellow", 0.04)))
        c_foam_cool = tuple(mix_pigments(("titanium_white", 0.58), ("phthalo_blue", 0.26), ("phthalo_green", 0.16)))

        for x0, x1, y_top, y_bot, sz in [
            (256, 334, 346, 356, 18), (288, 335, 336, 352, 16), (312, 336, 329, 346, 14),
            (370, 448, 346, 356, 18), (369, 418, 336, 352, 16), (368, 394, 329, 346, 14),
        ]:
            ym = 0.5 * (y_top + y_bot)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Filbert Brush · Solid granite canyon walls",
                "filbert", np.array([[x0, y_bot], [0.5 * (x0 + x1), ym], [x1, y_top]], dtype=np.float32),
                np.zeros(3, dtype=np.float32), np.array([0.85, 1.0, 0.90], dtype=np.float32),
                c_rock_dark, c_rock_moss, duration_sec=0.22,
                params={"size": sz, "opacity": 0.94, "step_px": 4.0, "blend_with_wet": 0.10}
            ))

        for kx, ky, kw in [(296, 344, 20), (322, 338, 18), (382, 338, 18), (408, 346, 20)]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Chiseled sunlit granite gorge ledges",
                "knife", np.array([[kx - kw * 0.45, ky], [kx + kw * 0.30, ky + 3]], dtype=np.float32),
                np.array([-0.22, -0.05], dtype=np.float32), np.array([0.85, 0.65], dtype=np.float32),
                c_rock_warm, c_rock_moss, duration_sec=0.22,
                params={"size": kw, "opacity": 0.82, "knife_break": True, "break_threshold": 0.36, "step_px": 3.5}
            ))

        for sx, sy, ssz in [(262, 344, 18), (294, 336, 18), (318, 330, 16), (384, 330, 16), (408, 338, 18), (442, 344, 18)]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Filbert Brush · Gorge shoreline pines & moss",
                "filbert", np.array([[sx - 5, sy + 2], [sx, sy - 7], [sx + 5, sy + 2]], dtype=np.float32),
                np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0.9, 1.0, 0.85], dtype=np.float32),
                c_pine, c_rock_moss, duration_sec=0.16,
                params={"size": ssz, "opacity": 0.90, "step_px": 4.0}
            ))

        for mx in [248, 274, 428, 454]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "2-Inch Brush · Blending gorge rock base into lake mist",
                "two_inch", np.array([[mx - 12, 358], [mx + 12, 356]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.45, 0.45], dtype=np.float32),
                c_foam_bright, c_foam_cool, duration_sec=0.16,
                params={"size": 24, "opacity": 0.16, "smudge_pull": 0.65, "step_px": 7.0}
            ))

        for wx0, wx1 in [(242, 332), (372, 462)]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Gorge shoreline waterlines",
                "liner", np.array([[wx0, 360], [wx1, 360]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.75, 0.65], dtype=np.float32),
                c_foam_bright, c_foam_cool, duration_sec=0.26,
                params={"size": 2.8, "opacity": 0.78, "step_px": 1.0, "use_km": False}
            ))

        for stream_x, sw, delay_y in [(345, 16, 330), (357, 18, 326), (351, 15, 334)]:
            pts_wf = np.array([
                [stream_x - 2, delay_y],
                [stream_x + 1, delay_y + 14],
                [stream_x + 2, 360],
                [stream_x + 1, 378],
            ], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Fan Brush · Cascading glacial waterfall curtains",
                "fan", pts_wf, np.array([0.0, 0.05, 0.08, 0.0], dtype=np.float32),
                np.array([0.75, 0.95, 1.0, 0.78], dtype=np.float32),
                c_foam_cool, c_foam_bright, duration_sec=0.55,
                params={"size": sw, "opacity": 0.86, "step_px": 3.5, "smudge_pull": 0.35}
            ))
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Sparkling waterfall crest highlights",
                "knife", pts_wf[:3], np.array([0.0, 0.05, 0.08], dtype=np.float32),
                np.array([0.85, 0.90, 0.75], dtype=np.float32),
                c_foam_bright, c_foam_cool, duration_sec=0.40,
                params={"size": sw * 0.78, "opacity": 0.85, "knife_break": True, "break_threshold": 0.34, "step_px": 3.0}
            ))

        for mx in np.linspace(322, 382, 7):
            my = 378 + self.rng.uniform(-3, 4)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Fan Brush · Tapping swirling waterfall mist",
                "fan", np.array([[mx - 8, my], [mx + 8, my - 3]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.8, 0.65], dtype=np.float32),
                c_foam_bright, c_foam_cool, duration_sec=0.22,
                params={"size": 26, "opacity": 0.56, "smudge_pull": 0.58, "step_px": 4.5}
            ))
        for k, ry in enumerate([384, 389, 395, 402]):
            rw = 36 + k * 12
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Expanding waterfall pool ripples",
                "knife", np.array([[350 - rw, ry], [350 + rw, ry]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.75, 0.6], dtype=np.float32),
                c_foam_bright, c_foam_cool, duration_sec=0.26,
                params={"size": 18, "opacity": 0.68 - k * 0.12, "knife_break": True, "break_threshold": 0.42, "step_px": 3.5}
            ))
        return cmds


class CabinAndFoothillsSuite:
    def __init__(self, width: int, height: int, seed: int = 50):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_cabin_and_birch_stage(self, stage_id: int = 7, stage_name: str = "Stage 7: Cedar Alpine Cabin, Hearth Smoke & Birch Grove") -> list[StrokeCommand]:
        cmds = []
        c_hill_dark = tuple(mix_pigments(("sap_green", 0.52), ("van_dyke_brown", 0.28), ("prussian_blue", 0.20)))
        c_hill_moss = tuple(mix_pigments(("sap_green", 0.45), ("yellow_ochre", 0.35), ("indian_yellow", 0.20)))
        c_wood_dark = tuple(mix_pigments(("van_dyke_brown", 0.72), ("midnight_black", 0.28)))
        c_wood_warm = tuple(mix_pigments(("dark_sienna", 0.45), ("yellow_ochre", 0.40), ("titanium_white", 0.15)))
        c_roof_snow = tuple(mix_pigments(("titanium_white", 0.84), ("lavender_mist", 0.10), ("yellow_ochre", 0.06)))
        c_roof_shad = tuple(mix_pigments(("lavender_mist", 0.52), ("prussian_blue", 0.28), ("titanium_white", 0.20)))
        c_glow = tuple(mix_pigments(("cadmium_yellow", 0.52), ("indian_yellow", 0.32), ("titanium_white", 0.16)))
        c_birch_white = tuple(mix_pigments(("titanium_white", 0.90), ("yellow_ochre", 0.06), ("lavender_mist", 0.04)))
        c_birch_leaf = tuple(mix_pigments(("cadmium_yellow", 0.44), ("indian_yellow", 0.34), ("sap_green", 0.22)))
        c_birch_gold = tuple(mix_pigments(("cadmium_yellow", 0.65), ("bright_red", 0.15), ("titanium_white", 0.20)))

        for y in np.linspace(366, 446, 7):
            x_start = 605 - (y - 366) * 0.45
            cmds.append(StrokeCommand(
                stage_id, stage_name, "1-Inch Brush · Sculpting sunlit mossy cabin knoll",
                "one_inch", np.array([[x_start, y], [840, y - 6], [1110, y + 6]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.85, 0.95, 0.85], dtype=np.float32),
                c_hill_dark, c_hill_moss, duration_sec=0.45,
                params={"size": 44, "opacity": 0.90, "step_px": 8.0, "blend_with_wet": 0.18}
            ))
        for tx, th, hw in [(685, 118, 28), (728, 134, 32), (855, 128, 30), (902, 140, 34)]:
            cmds.extend(paint_evergreen_tree(
                tx, 376 - th, th, hw, stage_id, stage_name, self.rng,
                detail_level=0.65, opacity=0.90, sun_on_left=True, duration_scale=0.55
            ))

        for yy in np.linspace(376, 418, 5):
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Filbert Brush · Blocking cabin shadow silhouette",
                "filbert", np.array([[762, yy], [836, yy]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.95, 0.95], dtype=np.float32),
                c_wood_dark, c_wood_dark, duration_sec=0.18,
                params={"size": 18, "opacity": 0.96, "step_px": 5.0}
            ))
        for yy in np.linspace(374, 418, 6):
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Weathered cedar log siding",
                "knife", np.array([[764, yy], [798, yy]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.92, 0.85], dtype=np.float32),
                c_wood_warm, c_wood_dark, duration_sec=0.20,
                params={"size": 16, "opacity": 0.94, "knife_break": True, "break_threshold": 0.36, "step_px": 3.5}
            ))
        for yy in np.linspace(380, 418, 5):
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Shaded cabin side timbers",
                "knife", np.array([[800, yy], [836, yy - 2]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.85, 0.80], dtype=np.float32),
                c_wood_dark, c_wood_warm, duration_sec=0.18,
                params={"size": 15, "opacity": 0.92, "knife_break": True, "break_threshold": 0.42, "step_px": 3.5}
            ))

        cmds.append(StrokeCommand(
            stage_id, stage_name, "Palette Knife · River-stone chimney",
            "knife", np.array([[812, 344], [812, 366]], dtype=np.float32),
            np.array([0.0, 0.0], dtype=np.float32), np.array([0.9, 0.9], dtype=np.float32),
            c_wood_dark, c_roof_shad, duration_sec=0.25,
            params={"size": 13, "opacity": 0.95, "knife_break": False, "step_px": 3.0}
        ))
        smoke_pts = np.array([[812, 340], [818, 322], [828, 302], [842, 282], [860, 264]], dtype=np.float32)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Filbert Brush · Wisp of cozy woodsmoke",
            "filbert", smoke_pts, np.zeros(5, dtype=np.float32),
            np.array([0.55, 0.45, 0.35, 0.25, 0.15], dtype=np.float32),
            c_roof_snow, c_roof_shad, duration_sec=0.55,
            params={"size": 14, "opacity": 0.26, "smudge_pull": 0.55, "step_px": 4.5}
        ))

        for k in range(5):
            t = k / 4.0
            pts_rl = np.array([[782 - t * 4, 354 + t * 2.5], [758, 378]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Snow-dusted cabin roof",
                "knife", pts_rl, np.array([-0.55, -0.55], dtype=np.float32),
                np.array([0.95, 0.85], dtype=np.float32),
                c_roof_snow, c_roof_shad, duration_sec=0.22,
                params={"size": 18, "opacity": 0.96, "knife_break": True, "break_threshold": 0.32, "step_px": 3.0}
            ))
            pts_rr = np.array([[784 + t * 8, 355 + t * 4], [838 + t * 3, 376 + t * 2]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Roof ridge overhang",
                "knife", pts_rr, np.array([0.35, 0.35], dtype=np.float32),
                np.array([0.92, 0.85], dtype=np.float32),
                c_roof_shad, c_roof_snow, duration_sec=0.22,
                params={"size": 18, "opacity": 0.94, "knife_break": True, "break_threshold": 0.36, "step_px": 3.0}
            ))

        cmds.append(StrokeCommand(
            stage_id, stage_name, "Script Liner · Cabin doorway",
            "liner", np.array([[776, 400], [776, 418]], dtype=np.float32),
            np.zeros(2, dtype=np.float32), np.array([0.95, 0.95], dtype=np.float32),
            c_wood_dark, tuple(PALETTE["midnight_black"].arr), duration_sec=0.22,
            params={"size": 8.5, "opacity": 0.96, "step_px": 2.0}
        ))
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Script Liner · Glowing warm amber lantern window",
            "liner", np.array([[790, 394], [790, 401]], dtype=np.float32),
            np.zeros(2, dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32),
            c_glow, tuple(PALETTE["titanium_white"].arr), duration_sec=0.30,
            params={"size": 8.5, "opacity": 0.98, "step_px": 2.0, "use_km": False}
        ))

        for fx in [692, 720, 746]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Rustic split-rail fence posts",
                "liner", np.array([[fx, 414], [fx, 429]], dtype=np.float32),
                np.zeros(2, dtype=np.float32), np.array([0.8, 0.9], dtype=np.float32),
                c_wood_dark, c_wood_warm, duration_sec=0.18,
                params={"size": 3.5, "opacity": 0.92, "step_px": 2.0}
            ))
        for ry in [418, 424]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Rustic fence rails",
                "liner", np.array([[688, ry], [750, ry - 2]], dtype=np.float32),
                np.zeros(2, dtype=np.float32), np.array([0.75, 0.70], dtype=np.float32),
                c_wood_warm, c_wood_dark, duration_sec=0.22,
                params={"size": 2.6, "opacity": 0.90, "step_px": 2.5}
            ))

        birches = [(668, 422, 92), (684, 425, 108), (702, 420, 84)]
        for bx, by_base, bh in birches:
            by_top = by_base - bh
            pts_b = np.array([[bx, by_base], [bx + self.rng.uniform(-4, 4), by_base - bh * 0.5], [bx + self.rng.uniform(-5, 5), by_top]], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Slender silver birch trunks",
                "liner", pts_b, np.zeros(3, dtype=np.float32),
                np.array([0.95, 0.75, 0.45], dtype=np.float32),
                c_birch_white, c_roof_shad, duration_sec=0.35,
                params={"size": 6.0, "opacity": 0.96, "step_px": 2.2}
            ))
            for k in range(3):
                ty = by_base - bh * (0.45 + 0.2 * k)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Script Liner · Delicate birch branches",
                    "liner", np.array([[bx, ty], [bx + (-1) ** k * 18, ty - 22]], dtype=np.float32),
                    np.zeros(2, dtype=np.float32), np.array([0.6, 0.25], dtype=np.float32),
                    c_wood_dark, c_birch_white, duration_sec=0.16,
                    params={"size": 2.4, "opacity": 0.85, "step_px": 2.0}
                ))
            for _ in range(7):
                lx = bx + self.rng.uniform(-22, 22)
                ly = by_top + self.rng.uniform(-8, 34)
                cmds.append(StrokeCommand(
                    stage_id, stage_name, "Filbert Brush · Golden autumn birch foliage",
                    "filbert", np.array([[lx - 6, ly], [lx + 6, ly - 3]], dtype=np.float32),
                    np.array([0.0, 0.0], dtype=np.float32), np.array([0.8, 0.65], dtype=np.float32),
                    c_birch_leaf, c_birch_gold, duration_sec=0.16,
                    params={"size": self.rng.uniform(16, 25), "opacity": 0.82, "step_px": 4.5, "blend_with_wet": 0.16}
                ))
        return cmds


class ForegroundBankSuite:
    def __init__(self, width: int, height: int, seed: int = 60):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_foreground_meadow_stage(self, stage_id: int = 8, stage_name: str = "Stage 8: Foreground Meadow Bank, Boulders & Wildflowers") -> list[StrokeCommand]:
        cmds = []
        c_bank_dark = tuple(mix_pigments(("van_dyke_brown", 0.45), ("sap_green", 0.35), ("midnight_black", 0.20)))
        c_grass_mid = tuple(mix_pigments(("sap_green", 0.56), ("yellow_ochre", 0.28), ("phthalo_green", 0.16)))
        c_grass_sun = tuple(mix_pigments(("cadmium_yellow", 0.42), ("sap_green", 0.38), ("yellow_ochre", 0.20)))
        c_path = tuple(mix_pigments(("yellow_ochre", 0.48), ("dark_sienna", 0.28), ("titanium_white", 0.24)))
        c_rock = tuple(mix_pigments(("van_dyke_brown", 0.55), ("prussian_blue", 0.25), ("titanium_white", 0.20)))
        c_rock_hi = tuple(mix_pigments(("yellow_ochre", 0.45), ("titanium_white", 0.40), ("dark_sienna", 0.15)))

        for y in np.linspace(475, 632, 9):
            x_edge = 185 + (y - 475) * 0.65 + self.rng.uniform(-15, 15)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "1-Inch Brush · Sculpting left mossy lakeshore bank",
                "one_inch", np.array([[0, y + 6], [x_edge * 0.55, y - 4], [x_edge, y + 4]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.9, 0.95, 0.8], dtype=np.float32),
                c_bank_dark, c_grass_mid, duration_sec=0.35,
                params={"size": 50, "opacity": 0.92, "step_px": 9.0, "blend_with_wet": 0.14}
            ))

        for y in np.linspace(430, 634, 11):
            x_edge = 655 - (y - 430) * 0.72 + self.rng.uniform(-14, 14)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "1-Inch Brush · Rich right alpine meadow peninsula",
                "one_inch", np.array([[x_edge, y + 4], [0.5 * (x_edge + 1115), y - 6], [1115, y + 4]], dtype=np.float32),
                np.array([np.pi * 0.5, np.pi * 0.5, np.pi * 0.5], dtype=np.float32),
                np.array([0.85, 0.95, 0.9], dtype=np.float32),
                c_bank_dark, c_grass_mid, duration_sec=0.38,
                params={"size": 52, "opacity": 0.93, "step_px": 9.0, "blend_with_wet": 0.14}
            ))

        path_pts = np.array([[775, 424], [748, 458], [722, 495], [740, 542], [790, 595], [842, 635]], dtype=np.float32)
        cmds.append(StrokeCommand(
            stage_id, stage_name, "Palette Knife · Winding warm alpine footpath",
            "knife", path_pts, np.zeros(len(path_pts), dtype=np.float32),
            np.array([0.45, 0.60, 0.75, 0.88, 0.95, 1.0], dtype=np.float32),
            c_path, c_rock_hi, duration_sec=0.85,
            params={"size": 28, "opacity": 0.78, "knife_break": True, "break_threshold": 0.36, "step_px": 4.0}
        ))

        for bx, by, bsz in [(135, 535, 34), (178, 565, 28), (642, 492, 32), (610, 535, 36), (670, 558, 28)]:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Filbert Brush · Mossy lakeside boulders",
                "filbert", np.array([[bx - bsz * 0.4, by], [bx + bsz * 0.4, by + 2]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.95, 0.85], dtype=np.float32),
                c_rock, c_bank_dark, duration_sec=0.25,
                params={"size": bsz, "opacity": 0.94, "step_px": 4.5}
            ))
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Sunlit boulder rims",
                "knife", np.array([[bx - bsz * 0.35, by - 4], [bx + bsz * 0.15, by - 2]], dtype=np.float32),
                np.array([-0.2, 0.0], dtype=np.float32), np.array([0.85, 0.65], dtype=np.float32),
                c_rock_hi, c_rock, duration_sec=0.22,
                params={"size": bsz * 0.75, "opacity": 0.85, "knife_break": True, "break_threshold": 0.40, "step_px": 3.5}
            ))

        for gx in list(np.linspace(18, 225, 16)) + list(np.linspace(615, 1085, 22)):
            gy = self.rng.uniform(495, 622)
            gh = self.rng.uniform(18, 38)
            lean = self.rng.uniform(-10, 10)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Sunlit foreground meadow grass",
                "liner", np.array([[gx, gy], [gx + lean * 0.5, gy - gh * 0.55], [gx + lean, gy - gh]], dtype=np.float32),
                np.zeros(3, dtype=np.float32), np.array([0.85, 0.6, 0.25], dtype=np.float32),
                c_grass_sun, c_grass_mid, duration_sec=0.14,
                params={"size": 3.6, "opacity": 0.88, "step_px": 2.5}
            ))

        flower_cols = [
            tuple(PALETTE["bright_red"].arr),
            tuple(PALETTE["cadmium_yellow"].arr),
            tuple(mix_pigments(("alizarin_crimson", 0.6), ("titanium_white", 0.4))),
        ]
        for _ in range(28):
            if self.rng.random() < 0.35:
                fx = self.rng.uniform(24, 210)
                fy = self.rng.uniform(515, 620)
            else:
                fx = self.rng.uniform(620, 995)
                fy = self.rng.uniform(460, 622)
            fc = flower_cols[int(self.rng.integers(0, len(flower_cols)))]
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Filbert Brush · Delicate meadow wildflowers",
                "filbert", np.array([[fx - 2, fy], [fx + 2, fy - 2]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.75, 0.65], dtype=np.float32),
                fc, tuple(PALETTE["titanium_white"].arr), duration_sec=0.12,
                params={"size": self.rng.uniform(6.5, 10.5), "opacity": 0.92, "step_px": 3.0, "use_km": False}
            ))
        return cmds


class HeroEvergreenSuite:
    def __init__(self, width: int, height: int, seed: int = 70):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_hero_trees_stage(self, stage_id: int = 9, stage_name: str = "Stage 9: Towering Hero Evergreen Pines") -> list[StrokeCommand]:
        cmds = []
        hero_trees = [
            (72.0,   148.0, 425.0, 94.0, 1.05),
            (162.0,  248.0, 315.0, 68.0, 0.95),
            (888.0,  218.0, 232.0, 54.0, 0.85),
            (952.0,  146.0, 360.0, 82.0, 1.00),
            (1042.0,  94.0, 465.0, 104.0, 1.12),
        ]
        for tx, ty_top, th, hw, det in hero_trees:
            cmds.extend(paint_evergreen_tree(
                tx, ty_top, th, hw, stage_id, stage_name, self.rng,
                detail_level=det, opacity=0.98, sun_on_left=True, duration_scale=0.85
            ))
        return cmds


class FinishingTouchesSuite:
    def __init__(self, width: int, height: int, seed: int = 80):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)

    def build_finishing_stage(self, stage_id: int = 10, stage_name: str = "Stage 10: Shimmering Waterlines, Birds & Artist Signature") -> list[StrokeCommand]:
        cmds = []
        c_sparkle = tuple(mix_pigments(("titanium_white", 0.88), ("cadmium_yellow", 0.08), ("phthalo_blue", 0.04)))
        c_water_cool = tuple(mix_pigments(("titanium_white", 0.65), ("phthalo_blue", 0.25), ("phthalo_green", 0.10)))
        c_refl_gold = tuple(mix_pigments(("cadmium_yellow", 0.55), ("indian_yellow", 0.30), ("titanium_white", 0.15)))
        c_bird = tuple(mix_pigments(("prussian_blue", 0.55), ("van_dyke_brown", 0.45)))
        c_sig = tuple(mix_pigments(("bright_red", 0.72), ("alizarin_crimson", 0.28)))

        for k, ry in enumerate(np.linspace(438, 568, 9)):
            w_r = 26.0 + k * 2.2 + self.rng.uniform(-4, 5)
            rx = 395.0 + self.rng.uniform(-24, 24)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Warm alpenglow reflection shimmer on water",
                "liner", np.array([[rx - w_r, ry], [rx + w_r, ry]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.70, 0.55], dtype=np.float32),
                c_refl_gold, c_sparkle, duration_sec=0.22,
                params={"size": 2.6, "opacity": 0.42 - k * 0.025, "step_px": 1.0, "use_km": False}
            ))

        shore_waterlines = [
            (224, 532, 272, 538),
            (268, 588, 322, 592),
            (544, 488, 598, 486),
            (504, 536, 568, 534),
            (464, 588, 532, 586),
        ]
        for x0, y0, x1, y1 in shore_waterlines:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Crisp sparkling lakeside waterlines",
                "liner", np.array([[x0, y0], [x1, y1]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.85, 0.72], dtype=np.float32),
                c_sparkle, c_water_cool, duration_sec=0.30,
                params={"size": 3.0, "opacity": 0.80, "step_px": 1.0, "use_km": False}
            ))

        for k in range(18):
            ry = self.rng.uniform(448, 624)
            rx = self.rng.uniform(265, 520)
            rw = self.rng.uniform(18, 44)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Palette Knife · Tranquil sunlight water ripples",
                "knife", np.array([[rx - rw, ry], [rx + rw, ry]], dtype=np.float32),
                np.array([0.0, 0.0], dtype=np.float32), np.array([0.65, 0.55], dtype=np.float32),
                c_sparkle, c_water_cool, duration_sec=0.18,
                params={"size": 18, "opacity": 0.55, "knife_break": True, "break_threshold": 0.44, "step_px": 3.5, "use_km": False}
            ))

        birds = [(338, 128, 10), (362, 118, 8.5), (382, 132, 7.5), (402, 124, 6.5)]
        for bx, by, span in birds:
            pts_bird = np.array([
                [bx - span, by + span * 0.25],
                [bx - span * 0.45, by - span * 0.28],
                [bx, by + span * 0.10],
                [bx + span * 0.45, by - span * 0.26],
                [bx + span, by + span * 0.22],
            ], dtype=np.float32)
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Soaring alpine birds",
                "liner", pts_bird, np.zeros(5, dtype=np.float32),
                np.array([0.3, 0.7, 0.9, 0.7, 0.3], dtype=np.float32),
                c_bird, c_bird, duration_sec=0.35,
                params={"size": 2.8, "opacity": 0.88, "step_px": 1.2}
            ))

        sig_strokes = [
            np.array([[1012, 622], [1016, 602], [1026, 601], [1024, 610], [1014, 612], [1027, 614], [1024, 622], [1012, 622]], dtype=np.float32),
            np.array([[1038, 622], [1042, 602], [1054, 602], [1052, 611], [1040, 612], [1054, 622], [1062, 619]], dtype=np.float32),
        ]
        for pts_s in sig_strokes:
            cmds.append(StrokeCommand(
                stage_id, stage_name, "Script Liner · Signing finished canvas in crimson",
                "liner", pts_s, np.zeros(len(pts_s), dtype=np.float32),
                np.full(len(pts_s), 0.75, dtype=np.float32),
                c_sig, tuple(PALETTE["bright_red"].arr), duration_sec=0.75,
                params={"size": 3.4, "opacity": 0.92, "step_px": 1.0, "use_km": False}
            ))
        return cmds


CANONICAL_W = 1120.0
CANONICAL_H = 640.0


def scale_commands(cmds: list[StrokeCommand], target_w: int, target_h: int) -> list[StrokeCommand]:
    sx = float(target_w) / CANONICAL_W
    sy = float(target_h) / CANONICAL_H
    if abs(sx - 1.0) < 1e-4 and abs(sy - 1.0) < 1e-4:
        return cmds

    s_mean = 0.5 * (sx + sy)
    scaled = []
    for c in cmds:
        new_pts = c.points.copy()
        new_pts[:, 0] *= sx
        new_pts[:, 1] *= sy
        new_params = dict(c.params)
        if "size" in new_params:
            new_params["size"] = float(new_params["size"]) * s_mean
        if "step_px" in new_params:
            new_params["step_px"] = max(1.0, float(new_params["step_px"]) * s_mean)
        if c.tool_type == "water_pull":
            new_params["x0"] = int(round(new_params["x0"] * sx))
            new_params["x1"] = int(round(new_params["x1"] * sx))
            new_params["y_shore"] = int(round(new_params["y_shore"] * sy))
            new_params["y_bottom"] = int(round(new_params["y_bottom"] * sy))
        scaled.append(StrokeCommand(
            stage_id=c.stage_id,
            stage_name=c.stage_name,
            technique_note=c.technique_note,
            tool_type=c.tool_type,
            points=new_pts,
            angles=c.angles,
            pressures=c.pressures,
            color_primary=c.color_primary,
            color_secondary=c.color_secondary,
            duration_sec=c.duration_sec,
            params=new_params,
        ))
    return scaled


def build_alpenglow_masterpiece(width: int = 1120, height: int = 640, seed: int = 2026) -> list[StrokeCommand]:
    cw, ch = int(CANONICAL_W), int(CANONICAL_H)
    cmds: list[StrokeCommand] = []

    sky = SkyAndCloudsSuite(cw, ch, seed=seed + 1)
    mtn = AlpineMountainSuite(cw, ch, seed=seed + 2)
    water = ShorelineAndWaterSuite(cw, ch, seed=seed + 3)
    gorge = WaterfallGorgeSuite(cw, ch, seed=seed + 4)
    cabin = CabinAndFoothillsSuite(cw, ch, seed=seed + 5)
    bank = ForegroundBankSuite(cw, ch, seed=seed + 6)
    trees = HeroEvergreenSuite(cw, ch, seed=seed + 7)
    finish = FinishingTouchesSuite(cw, ch, seed=seed + 8)

    cmds.extend(sky.build_liquid_white_stage())
    cmds.extend(sky.build_alpenglow_sky_stage())
    cmds.extend(mtn.build_distant_range_stage())
    cmds.extend(mtn.build_hero_massif_stage())
    cmds.extend(water.build_shoreline_and_lake_stage())
    cmds.extend(gorge.build_waterfall_gorge_stage())
    cmds.extend(cabin.build_cabin_and_birch_stage())
    cmds.extend(bank.build_foreground_meadow_stage())
    cmds.extend(trees.build_hero_trees_stage())
    cmds.extend(finish.build_finishing_stage())

    return scale_commands(cmds, width, height)


# =============================================================================
# 5. STUDIO EASEL COMPOSITOR & 2.5D TOOL SPRITES
# =============================================================================

def _load_font(candidates: list[str], size: int):
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_SERIF_ITALIC = [
    "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
    "C:/Windows/Fonts/georgiai.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]
FONT_SERIF_BOLD = [
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]
FONT_SANS = [
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
FONT_SANS_BOLD = [
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


class ToolSpriteRenderer:
    def __init__(self):
        self._cache = {}

    def _draw_tool_rgba(self, tool_type: str, tip_rgb_u8: tuple[int, int, int]) -> tuple[np.ndarray, tuple[int, int]]:
        cq = tuple((c // 16) * 16 for c in tip_rgb_u8)
        key = (tool_type, cq)
        if key in self._cache:
            return self._cache[key]

        W, H = 220, 220
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        drw = ImageDraw.Draw(img)
        tip = (38, 42)
        tr, tg, tb = tip_rgb_u8

        if tool_type in ("two_inch", "one_inch"):
            bw = 54 if tool_type == "two_inch" else 34
            drw.polygon([(tip[0] + 22, tip[1] + 24), (tip[0] + 22 + bw * 0.55, tip[1] + 24 - bw * 0.25),
                         (tip[0] + 150, tip[1] + 145), (tip[0] + 128, tip[1] + 162)],
                        fill=(92, 52, 30, 245))
            drw.polygon([(tip[0] + 10, tip[1] + 12), (tip[0] + 10 + bw * 0.72, tip[1] + 12 - bw * 0.35),
                         (tip[0] + 26 + bw * 0.55, tip[1] + 28 - bw * 0.25), (tip[0] + 24, tip[1] + 30)],
                        fill=(196, 168, 92, 255))
            drw.polygon([(tip[0] - 8, tip[1] - 6), (tip[0] - 8 + bw * 0.80, tip[1] - 6 - bw * 0.40),
                         (tip[0] + 12 + bw * 0.72, tip[1] + 14 - bw * 0.35), (tip[0] + 10, tip[1] + 16)],
                        fill=(226, 212, 185, 250))
            drw.polygon([(tip[0] - 9, tip[1] - 7), (tip[0] - 9 + bw * 0.80, tip[1] - 7 - bw * 0.40),
                         (tip[0] - 1 + bw * 0.78, tip[1] + 1 - bw * 0.38), (tip[0] - 1, tip[1] + 2)],
                        fill=(tr, tg, tb, 245))
        elif tool_type == "fan":
            drw.line([(tip[0] + 22, tip[1] + 24), (tip[0] + 155, tip[1] + 155)], fill=(72, 42, 26, 245), width=7)
            drw.line([(tip[0] + 14, tip[1] + 15), (tip[0] + 30, tip[1] + 32)], fill=(195, 200, 205, 255), width=8)
            drw.polygon([(tip[0] - 18, tip[1] - 4), (tip[0] + 8, tip[1] - 24), (tip[0] + 17, tip[1] + 17)],
                        fill=(228, 216, 192, 245))
            drw.arc([tip[0] - 22, tip[1] - 26, tip[0] + 22, tip[1] + 18], 185, 310, fill=(tr, tg, tb, 240), width=6)
        elif tool_type == "knife":
            drw.polygon([(tip[0], tip[1]), (tip[0] + 28, tip[1] + 10),
                         (tip[0] + 44, tip[1] + 36), (tip[0] + 16, tip[1] + 24)],
                        fill=(208, 214, 222, 250))
            drw.line([(tip[0] + 2, tip[1] + 1), (tip[0] + 42, tip[1] + 34)], fill=(246, 248, 252, 255), width=2)
            drw.line([(tip[0], tip[1]), (tip[0] + 18, tip[1] + 23)], fill=(tr, tg, tb, 255), width=4)
            drw.line([(tip[0] + 42, tip[1] + 35), (tip[0] + 60, tip[1] + 48)], fill=(175, 180, 188, 255), width=4)
            drw.line([(tip[0] + 60, tip[1] + 48), (tip[0] + 145, tip[1] + 132)], fill=(86, 36, 28, 250), width=13)
        elif tool_type == "filbert":
            drw.line([(tip[0] + 16, tip[1] + 18), (tip[0] + 145, tip[1] + 148)], fill=(54, 72, 92, 245), width=9)
            drw.line([(tip[0] + 9, tip[1] + 10), (tip[0] + 22, tip[1] + 23)], fill=(195, 198, 205, 255), width=10)
            drw.ellipse([tip[0] - 6, tip[1] - 6, tip[0] + 14, tip[1] + 14], fill=(216, 196, 165, 245))
            drw.ellipse([tip[0] - 6, tip[1] - 6, tip[0] + 6, tip[1] + 6], fill=(tr, tg, tb, 245))
        else:
            drw.line([(tip[0] + 12, tip[1] + 14), (tip[0] + 140, tip[1] + 142)], fill=(45, 55, 68, 245), width=5)
            drw.line([(tip[0] + 6, tip[1] + 7), (tip[0] + 16, tip[1] + 17)], fill=(205, 208, 215, 255), width=6)
            drw.polygon([(tip[0] - 2, tip[1] - 2), (tip[0] + 10, tip[1] + 4), (tip[0] + 5, tip[1] + 11)],
                        fill=(tr, tg, tb, 250))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        res = (arr, tip)
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = res
        return res

    def composite_tool(
        self, frame_rgb: np.ndarray, tool_type: str, x: float, y: float,
        tip_rgb_u8: tuple[int, int, int], lift: float = 0.0, tilt_rad: float = 0.0
    ):
        if tool_type in ("liquid_white", "water_pull"):
            tool_type = "two_inch"
        rgba, (ax, ay) = self._draw_tool_rgba(tool_type, tip_rgb_u8)
        sh, sw = rgba.shape[:2]

        deg = float(np.clip(np.degrees(tilt_rad) * 0.22, -18.0, 18.0))
        if abs(deg) > 1.5:
            M = cv2.getRotationMatrix2D((ax, ay), deg, 1.0)
            rgba = cv2.warpAffine(rgba, M, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)

        px = int(round(x - ax + lift * 10.0))
        py = int(round(y - ay - lift * 12.0))
        sh_off_x = int(round(7 + lift * 14))
        sh_off_y = int(round(9 + lift * 16))
        self._alpha_blit(frame_rgb, rgba[:, :, 3] * (0.28 - 0.10 * lift), None, px + sh_off_x, py + sh_off_y, is_shadow=True)
        self._alpha_blit(frame_rgb, rgba[:, :, 3] * 0.94, rgba[:, :, :3], px, py, is_shadow=False)

    @staticmethod
    def _alpha_blit(dst: np.ndarray, alpha: np.ndarray, rgb_f: np.ndarray | None, x0: int, y0: int, is_shadow: bool = False):
        H, W = dst.shape[:2]
        sh, sw = alpha.shape
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(W, x0 + sw), min(H, y0 + sh)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        a = alpha[sy0:sy1, sx0:sx1][..., None]
        roi = dst[dy0:dy1, dx0:dx1].astype(np.float32)
        if is_shadow:
            dst[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - a), 0, 255).astype(np.uint8)
        else:
            src = rgb_f[sy0:sy1, sx0:sx1] * 255.0
            dst[dy0:dy1, dx0:dx1] = np.clip(roi * (1.0 - a) + src * a, 0, 255).astype(np.uint8)


class StudioFrameCompositor:
    def __init__(
        self, out_w: int = 1280, out_h: int = 720, canvas_w: int = 1120, canvas_h: int = 640,
        title: str = "Alpenglow Majesty over Emerald Tarn",
        subtitle: str = "Wet-on-Wet Oil Painting Study · Procedural Brush & Palette Knife Studio"
    ):
        self.out_w = out_w
        self.out_h = out_h
        self.cw = canvas_w
        self.ch = canvas_h
        self.cx0 = (out_w - canvas_w) // 2
        self.cy0 = 24
        self.title = title
        self.subtitle = subtitle

        self.f_title = _load_font(FONT_SERIF_BOLD, 42)
        self.f_sub = _load_font(FONT_SERIF_ITALIC, 20)
        self.f_hud_stage = _load_font(FONT_SERIF_BOLD, 17)
        self.f_hud_note = _load_font(FONT_SANS, 14)
        self.f_hud_small = _load_font(FONT_SANS_BOLD, 12)

        self.backdrop = self._build_studio_backdrop()
        self.tools = ToolSpriteRenderer()
        self._hud_cache = {}

    def _build_studio_backdrop(self) -> np.ndarray:
        yy, xx = np.mgrid[0:self.out_h, 0:self.out_w].astype(np.float32)
        dx = (xx - self.out_w * 0.45) / (self.out_w * 0.65)
        dy = (yy - self.out_h * 0.40) / (self.out_h * 0.65)
        rad = np.clip(dx * dx + dy * dy, 0.0, 1.4)
        bg = np.zeros((self.out_h, self.out_w, 3), dtype=np.float32)
        bg[:, :, 0] = 44.0 - 18.0 * rad
        bg[:, :, 1] = 38.0 - 16.0 * rad
        bg[:, :, 2] = 32.0 - 14.0 * rad
        rng = np.random.default_rng(9)
        bg += rng.normal(0.0, 1.4, size=bg.shape).astype(np.float32)

        pil = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB")
        drw = ImageDraw.Draw(pil)

        mast_x0 = self.out_w // 2 - 22
        mast_x1 = self.out_w // 2 + 22
        drw.rectangle([mast_x0, 0, mast_x1, self.out_h], fill=(56, 36, 22))
        drw.rectangle([mast_x0 + 4, 0, mast_x0 + 12, self.out_h], fill=(74, 48, 29))

        drw.rectangle([self.out_w // 2 - 42, 4, self.out_w // 2 + 42, self.cy0 + 4], fill=(68, 42, 24))
        drw.rectangle([self.out_w // 2 - 38, 6, self.out_w // 2 + 38, 12], fill=(92, 58, 34))

        sh_img = Image.new("RGBA", (self.out_w, self.out_h), (0, 0, 0, 0))
        s_drw = ImageDraw.Draw(sh_img)
        s_drw.rectangle([self.cx0 - 6, self.cy0 - 4, self.cx0 + self.cw + 12, self.cy0 + self.ch + 16], fill=(0, 0, 0, 140))
        sh_arr = cv2.GaussianBlur(np.asarray(sh_img), (25, 25), 9.0)
        pil = Image.alpha_composite(pil.convert("RGBA"), Image.fromarray(sh_arr)).convert("RGB")

        drw = ImageDraw.Draw(pil)
        tray_y0 = self.cy0 + self.ch + 1
        drw.rectangle([self.cx0 - 34, tray_y0, self.cx0 + self.cw + 34, tray_y0 + 16], fill=(76, 48, 28))
        drw.rectangle([self.cx0 - 34, tray_y0, self.cx0 + self.cw + 34, tray_y0 + 4], fill=(104, 68, 40))
        drw.rectangle([self.cx0 - 2, self.cy0 - 2, self.cx0 + self.cw + 1, self.cy0 + self.ch + 1], outline=(218, 210, 192), width=2)
        return np.asarray(pil, dtype=np.uint8)

    def _get_hud_strip(self, stage_id: int, stage_name: str, note: str, c_pri: tuple, c_sec: tuple) -> np.ndarray:
        key = (stage_id, note, tuple(int(v * 255) for v in c_pri))
        if key in self._hud_cache:
            return self._hud_cache[key]

        strip_h = 56
        hud = Image.new("RGBA", (self.out_w, strip_h), (20, 17, 15, 225))
        drw = ImageDraw.Draw(hud)

        drw.rounded_rectangle([24, 10, 122, 46], radius=6, fill=(186, 132, 68, 235))
        drw.text((73, 28), f"STAGE {stage_id}/10", font=self.f_hud_small, fill=(20, 16, 12, 255), anchor="mm")

        drw.text((138, 17), stage_name, font=self.f_hud_stage, fill=(244, 236, 220, 255), anchor="lm")
        drw.text((138, 39), note, font=self.f_hud_note, fill=(198, 188, 172, 240), anchor="lm")

        sw_x0 = self.out_w - 285
        drw.text((sw_x0 - 12, 28), "ACTIVE OIL MIX", font=self.f_hud_small, fill=(168, 158, 144, 220), anchor="rm")
        c1 = tuple(int(np.clip(v * 255, 0, 255)) for v in c_pri) + (255,)
        c2 = tuple(int(np.clip(v * 255, 0, 255)) for v in c_sec) + (255,)
        drw.rounded_rectangle([sw_x0, 13, sw_x0 + 38, 43], radius=5, fill=c1, outline=(225, 216, 200, 180), width=1)
        drw.rounded_rectangle([sw_x0 + 44, 13, sw_x0 + 70, 43], radius=5, fill=c2, outline=(225, 216, 200, 140), width=1)

        arr = np.asarray(hud, dtype=np.uint8)
        if len(self._hud_cache) > 128:
            self._hud_cache.clear()
        self._hud_cache[key] = arr
        return arr

    def compose_painting_frame(
        self, canvas_rgb: np.ndarray, stage_id: int, stage_name: str, technique_note: str,
        tool_type: str | None, cursor_xy: tuple[float, float] | None, cursor_angle: float,
        cursor_lift: float, color_primary: tuple, color_secondary: tuple,
        progress: float, elapsed_sec: float, total_sec: float
    ) -> np.ndarray:
        frame = self.backdrop.copy()
        frame[self.cy0:self.cy0 + self.ch, self.cx0:self.cx0 + self.cw] = canvas_rgb

        if tool_type is not None and cursor_xy is not None:
            tip_u8 = tuple(int(np.clip(v * 255, 0, 255)) for v in color_primary)
            self.tools.composite_tool(
                frame, tool_type, self.cx0 + cursor_xy[0], self.cy0 + cursor_xy[1],
                tip_u8, lift=cursor_lift, tilt_rad=cursor_angle,
            )

        y_hud = self.out_h - 56
        hud_rgba = self._get_hud_strip(stage_id, stage_name, technique_note, color_primary, color_secondary)
        a = hud_rgba[:, :, 3:4].astype(np.float32) / 255.0
        roi = frame[y_hud:self.out_h, :].astype(np.float32)
        frame[y_hud:self.out_h, :] = np.clip(roi * (1.0 - a) + hud_rgba[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)

        bar_x0, bar_x1 = self.out_w - 200, self.out_w - 24
        cv2.rectangle(frame, (bar_x0, y_hud + 36), (bar_x1, y_hud + 41), (55, 50, 46), -1)
        fill_x = int(bar_x0 + (bar_x1 - bar_x0) * np.clip(progress, 0.0, 1.0))
        cv2.rectangle(frame, (bar_x0, y_hud + 36), (fill_x, y_hud + 41), (218, 162, 86), -1)

        t_str = f"{int(elapsed_sec // 60):02d}:{int(elapsed_sec % 60):02d} / {int(total_sec // 60):02d}:{int(total_sec % 60):02d}"
        cv2.putText(frame, t_str, (bar_x0, y_hud + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (224, 214, 198), 1, cv2.LINE_AA)
        return frame

    def render_intro_frame(self, t_norm: float) -> np.ndarray:
        frame = self.backdrop.copy()
        frame[self.cy0:self.cy0 + self.ch, self.cx0:self.cx0 + self.cw] = np.array([242, 238, 230], dtype=np.uint8)

        alpha_card = float(np.clip(1.0 - max(0.0, (t_norm - 0.65) / 0.35), 0.0, 1.0))
        if alpha_card > 0.01:
            overlay = Image.new("RGBA", (self.out_w, self.out_h), (24, 20, 17, int(215 * alpha_card)))
            drw = ImageDraw.Draw(overlay)
            a_txt = int(255 * alpha_card)
            drw.text((self.out_w // 2, self.out_h // 2 - 42), self.title, font=self.f_title, fill=(248, 240, 222, a_txt), anchor="mm")
            drw.line([(self.out_w // 2 - 180, self.out_h // 2 - 4), (self.out_w // 2 + 180, self.out_h // 2 - 4)], fill=(212, 160, 88, a_txt), width=2)
            drw.text((self.out_w // 2, self.out_h // 2 + 26), self.subtitle, font=self.f_sub, fill=(214, 200, 178, a_txt), anchor="mm")
            drw.text((self.out_w // 2, self.out_h // 2 + 68), "10-Stage Wet-on-Wet Master Study · Kubelka-Munk Oil Physics", font=self.f_hud_note, fill=(176, 162, 142, a_txt), anchor="mm")
            ov_np = np.asarray(overlay)
            a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
            frame = np.clip(frame.astype(np.float32) * (1.0 - a) + ov_np[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
        return frame

    def render_outro_showcase_frame(self, final_canvas_rgb: np.ndarray, t_norm: float) -> np.ndarray:
        ease = 0.5 - 0.5 * np.cos(np.pi * np.clip(t_norm, 0.0, 1.0))
        studio = self.backdrop.copy()
        studio[self.cy0:self.cy0 + self.ch, self.cx0:self.cx0 + self.cw] = final_canvas_rgb

        zoom_frac = ease * 1.00
        x0 = int(round(self.cx0 * zoom_frac))
        y0 = int(round(self.cy0 * zoom_frac))
        x1 = int(round(self.out_w - (self.out_w - (self.cx0 + self.cw)) * zoom_frac))
        y1 = int(round(self.out_h - (self.out_h - (self.cy0 + self.ch)) * zoom_frac))
        crop = studio[y0:y1, x0:x1]
        zoomed = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)

        if t_norm > 0.25:
            a_lbl = float(np.clip((t_norm - 0.25) / 0.30, 0.0, 1.0))
            ov = Image.new("RGBA", (self.out_w, self.out_h), (0, 0, 0, 0))
            drw = ImageDraw.Draw(ov)
            drw.rounded_rectangle([32, self.out_h - 88, 535, self.out_h - 24], radius=8, fill=(20, 17, 14, int(205 * a_lbl)))
            drw.text((50, self.out_h - 66), f'"{self.title}"', font=self.f_hud_stage, fill=(248, 240, 224, int(255 * a_lbl)), anchor="lm")
            drw.text((50, self.out_h - 40), "Oil on Stretched Linen · Bob Ross Wet-on-Wet Studio Mode", font=self.f_hud_note, fill=(204, 188, 164, int(240 * a_lbl)), anchor="lm")
            ov_np = np.asarray(ov)
            a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
            zoomed = np.clip(zoomed.astype(np.float32) * (1.0 - a) + ov_np[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)
        return zoomed


# =============================================================================
# 6. PROCEDURAL ASMR STEREO AUDIO ENGINE
# =============================================================================

def _bandpass_noise(n_samples: int, low_hz: float, high_hz: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, n_samples).astype(np.float32)
    nyq = 0.5 * sr
    lo = np.clip(low_hz / nyq, 0.001, 0.95)
    hi = np.clip(high_hz / nyq, lo + 0.01, 0.98)
    b, a = butter(2, [lo, hi], btype="band")
    return lfilter(b, a, white).astype(np.float32)


class ASMRSoundscapeEngine:
    def __init__(self, sample_rate: int = 44100, seed: int = 2026):
        self.sr = sample_rate
        self.rng = np.random.default_rng(seed)

    def render_wav(self, out_wav_path: str, total_duration_sec: float, stroke_events: list[dict]):
        sr = self.sr
        n_tot = int(np.ceil(total_duration_sec * sr))
        t = np.arange(n_tot, dtype=np.float32) / float(sr)

        room = _bandpass_noise(n_tot, 65.0, 380.0, sr, self.rng) * 0.018

        pad_freqs = [(87.31, 0.022), (130.81, 0.018), (196.00, 0.014), (220.00, 0.012), (329.63, 0.008)]
        pad_l = np.zeros(n_tot, dtype=np.float32)
        pad_r = np.zeros(n_tot, dtype=np.float32)
        for idx, (f0, amp) in enumerate(pad_freqs):
            lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * (0.045 + idx * 0.013) * t + idx * 1.1)
            detune = 1.0 + 0.0018 * np.sin(2.0 * np.pi * 0.07 * t + idx)
            pad_l += (np.sin(2.0 * np.pi * f0 * t) * amp * lfo).astype(np.float32)
            pad_r += (np.sin(2.0 * np.pi * (f0 * detune) * t + 0.35) * amp * lfo).astype(np.float32)

        fade_in = np.clip(t / 2.5, 0.0, 1.0)
        fade_out = np.clip((total_duration_sec - t) / 3.5, 0.0, 1.0)
        env_bed = (fade_in * fade_out).astype(np.float32)

        left = (room + pad_l) * env_bed
        right = (room * 0.92 + _bandpass_noise(n_tot, 70.0, 360.0, sr, self.rng) * 0.006 + pad_r) * env_bed

        n_tex = sr * 6
        tex_brush_soft = _bandpass_noise(n_tex, 320.0, 2600.0, sr, self.rng)
        tex_brush_tap = _bandpass_noise(n_tex, 500.0, 3600.0, sr, self.rng)
        tex_knife_scrape = _bandpass_noise(n_tex, 1200.0, 5800.0, sr, self.rng)
        tex_liner = _bandpass_noise(n_tex, 900.0, 3200.0, sr, self.rng)

        for idx, ev in enumerate(stroke_events):
            i0 = max(0, int(ev["t_start"] * sr))
            i1 = min(n_tot, int(ev["t_end"] * sr))
            seg_len = i1 - i0
            if seg_len < 64:
                continue

            tool = ev["tool_type"]
            vel = float(np.clip(ev.get("velocity", 180.0) / 350.0, 0.25, 1.35))
            pan = float(np.clip(ev.get("x_norm", 0.5), 0.1, 0.9))
            g_l = np.sqrt(1.0 - pan * 0.65)
            g_r = np.sqrt(0.35 + pan * 0.65)

            u = np.linspace(0.0, np.pi, seg_len, dtype=np.float32)
            env = np.sin(u) ** 0.75

            if tool in ("two_inch", "one_inch", "liquid_white", "water_pull"):
                tex_arr, amp = tex_brush_soft, 0.048 * vel
            elif tool in ("fan", "filbert"):
                tex_arr, amp = tex_brush_tap, 0.036 * vel
            elif tool == "knife":
                tex_arr, amp = tex_knife_scrape, 0.044 * vel
            else:
                tex_arr, amp = tex_liner, 0.022 * vel

            if seg_len <= n_tex:
                off = (idx * 7919) % max(1, n_tex - seg_len)
                src = tex_arr[off:off + seg_len]
            else:
                src = np.resize(tex_arr, seg_len)

            foley = src * env * amp
            left[i0:i1] += foley * g_l
            right[i0:i1] += foley * g_r

        stereo = np.stack([left, right], axis=1)
        stereo = np.tanh(stereo * 1.15) * 0.85
        pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

        with wave.open(out_wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


# =============================================================================
# 7. VIDEO PIPELINE (DIRECT 720p STREAMING TO FFMPEG)
# =============================================================================

class BobRossVideoPipeline:
    def __init__(
        self, canvas_w: int = 1120, canvas_h: int = 640, out_w: int = 1280, out_h: int = 720,
        fps: int = 24, title: str = "Alpenglow Majesty over Emerald Tarn", seed: int = 42
    ):
        self.cw = canvas_w
        self.ch = canvas_h
        self.out_w = out_w
        self.out_h = out_h
        self.fps = fps
        self.title = title
        self.seed = seed

    def render_video(
        self, commands: list[StrokeCommand], out_mp4_path: str, target_duration_sec: float = 750.0,
        intro_sec: float = 4.5, outro_sec: float = 9.0, crf: int = 19, preset: str = "veryfast",
        with_audio: bool = True, verbose: bool = True
    ) -> dict:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to render MP4 video.")

        t_wall0 = time.time()
        os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)

        paint_budget = max(10.0, target_duration_sec - intro_sec - outro_sec)
        raw_sum = sum(max(0.05, c.duration_sec) for c in commands)
        time_scale = paint_budget / max(1e-6, raw_sum)

        timeline = []
        t_cur = intro_sec
        stroke_events_audio = []

        for cmd in commands:
            dur = max(1.0 / self.fps, cmd.duration_sec * time_scale)
            t_start = t_cur
            t_end = t_cur + dur
            t_cur = t_end

            if cmd.tool_type in ("liquid_white", "water_pull"):
                pts = cmd.points
                angs = cmd.angles
                press = cmd.pressures
            else:
                step_px = cmd.params.get("step_px", 5.0 if cmd.tool_type != "liner" else 1.5)
                pts, angs, press = PaintEngine.resample_stroke(cmd, step_px=step_px)

            timeline.append({
                "cmd": cmd,
                "pts": pts,
                "angs": angs,
                "press": press,
                "t_start": t_start,
                "t_end": t_end,
                "executed_idx": 0,
                "done": False,
                "pickup_state": np.array(cmd.color_primary, dtype=np.float32),
            })

            p0 = pts[0] if len(pts) > 0 else np.array([self.cw * 0.5, self.ch * 0.5])
            p1 = pts[-1] if len(pts) > 0 else p0
            dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            stroke_events_audio.append({
                "t_start": t_start,
                "t_end": t_end,
                "tool_type": cmd.tool_type,
                "x_norm": float(0.5 * (p0[0] + p1[0]) / self.cw),
                "velocity": dist / max(0.05, dur),
            })

        total_sec = t_cur + outro_sec
        total_frames = int(round(total_sec * self.fps))

        tmp_wav = out_mp4_path + ".tmp_asmr.wav"
        if with_audio:
            if verbose:
                print(f"[Audio] Synthesizing {total_sec:.1f}s stereo ASMR soundscape ({len(stroke_events_audio)} strokes)...")
            asmr = ASMRSoundscapeEngine(sample_rate=44100, seed=self.seed + 99)
            asmr.render_wav(tmp_wav, total_sec, stroke_events_audio)

        cmd_ff = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{self.out_w}x{self.out_h}", "-pix_fmt", "bgr24",
            "-r", str(self.fps), "-i", "-",
        ]
        if with_audio and os.path.exists(tmp_wav):
            cmd_ff += ["-i", tmp_wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd_ff += [
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4_path,
        ]
        proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        canvas = OilCanvas(self.cw, self.ch, seed=self.seed)
        engine = PaintEngine(canvas, seed=self.seed + 700)
        comp = StudioFrameCompositor(self.out_w, self.out_h, self.cw, self.ch, title=self.title)

        n_intro = int(round(intro_sec * self.fps))
        n_paint_end = int(round(t_cur * self.fps))
        active_ptr = 0
        n_tl = len(timeline)
        prev_cursor = np.array([self.cw * 0.5, self.ch * 0.5], dtype=np.float32)

        if verbose:
            print(f"[Video] Streaming {total_frames} frames ({total_sec:.1f}s @ {self.fps}fps) to {out_mp4_path}...")

        for f_idx in range(total_frames):
            t_now = (f_idx + 1) / float(self.fps)

            if f_idx < n_intro:
                t_norm = f_idx / max(1, n_intro - 1)
                frame_rgb = comp.render_intro_frame(t_norm)
            elif f_idx < n_paint_end:
                dirty_union = None
                cur_entry = timeline[min(active_ptr, n_tl - 1)]

                while active_ptr < n_tl and timeline[active_ptr]["t_start"] <= t_now:
                    ent = timeline[active_ptr]
                    cmd = ent["cmd"]
                    if cmd.tool_type in ("liquid_white", "water_pull"):
                        if not ent["done"]:
                            box = engine.execute_command_full(cmd, defer_lighting=True)
                            ent["done"] = True
                            if box is not None:
                                dirty_union = box if dirty_union is None else (
                                    min(dirty_union[0], box[0]), min(dirty_union[1], box[1]),
                                    max(dirty_union[2], box[2]), max(dirty_union[3], box[3]),
                                )
                        cur_entry = ent
                        if ent["t_end"] <= t_now:
                            active_ptr += 1
                            continue
                        else:
                            break
                    else:
                        n_pts = len(ent["pts"])
                        frac = np.clip((t_now - ent["t_start"]) / max(1e-6, ent["t_end"] - ent["t_start"]), 0.0, 1.0)
                        target_i = int(np.ceil(frac * n_pts))
                        if target_i > ent["executed_idx"]:
                            box = engine.execute_subrange(
                                cmd, ent["pts"], ent["angs"], ent["press"],
                                ent["executed_idx"], target_i,
                                pickup_state=ent["pickup_state"],
                                defer_lighting=True,
                            )
                            ent["executed_idx"] = target_i
                            if box is not None:
                                dirty_union = box if dirty_union is None else (
                                    min(dirty_union[0], box[0]), min(dirty_union[1], box[1]),
                                    max(dirty_union[2], box[2]), max(dirty_union[3], box[3]),
                                )
                        cur_entry = ent
                        if ent["t_end"] <= t_now and ent["executed_idx"] >= n_pts:
                            ent["done"] = True
                            active_ptr += 1
                            continue
                        else:
                            break

                if dirty_union is not None:
                    canvas.refresh_lit_region(*dirty_union)

                cmd_cur = cur_entry["cmd"]
                pts_cur = cur_entry["pts"]
                angs_cur = cur_entry["angs"]
                if len(pts_cur) > 0:
                    idx_pt = min(len(pts_cur) - 1, max(0, cur_entry["executed_idx"] - 1))
                    target_xy = pts_cur[idx_pt]
                    prev_cursor = prev_cursor * 0.45 + target_xy * 0.55
                    cur_ang = float(angs_cur[idx_pt]) if len(angs_cur) > idx_pt else 0.0
                    dist_jump = float(np.hypot(target_xy[0] - prev_cursor[0], target_xy[1] - prev_cursor[1]))
                    lift = float(np.clip(dist_jump / 90.0, 0.0, 1.0))
                else:
                    cur_ang = 0.0
                    lift = 0.0

                prog = (t_now - intro_sec) / max(1e-6, paint_budget)
                frame_rgb = comp.compose_painting_frame(
                    canvas.get_lit_image_rgb(),
                    cmd_cur.stage_id,
                    cmd_cur.stage_name,
                    cmd_cur.technique_note,
                    cmd_cur.tool_type,
                    (float(prev_cursor[0]), float(prev_cursor[1])),
                    cur_ang,
                    lift,
                    cmd_cur.color_primary,
                    cmd_cur.color_secondary,
                    prog,
                    t_now - intro_sec,
                    paint_budget,
                )
            else:
                while active_ptr < n_tl:
                    ent = timeline[active_ptr]
                    if not ent["done"]:
                        if ent["cmd"].tool_type in ("liquid_white", "water_pull"):
                            engine.execute_command_full(ent["cmd"], defer_lighting=True)
                        elif ent["executed_idx"] < len(ent["pts"]):
                            engine.execute_subrange(
                                ent["cmd"], ent["pts"], ent["angs"], ent["press"],
                                ent["executed_idx"], len(ent["pts"]),
                                pickup_state=ent["pickup_state"], defer_lighting=True,
                            )
                        ent["done"] = True
                    active_ptr += 1
                if f_idx == n_paint_end:
                    canvas.refresh_lit_region(0, 0, self.cw, self.ch)

                t_norm = (f_idx - n_paint_end) / max(1, total_frames - n_paint_end - 1)
                frame_rgb = comp.render_outro_showcase_frame(canvas.get_lit_image_rgb(), t_norm)

            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            proc.stdin.write(frame_bgr.tobytes())

            if verbose and (f_idx + 1) % (self.fps * 15) == 0:
                dt = time.time() - t_wall0
                print(f"  Frame {f_idx + 1}/{total_frames} ({100.0 * (f_idx + 1) / total_frames:.1f}%) | {dt:.1f}s ({(f_idx + 1) / dt:.1f} fps)")

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (rc={ret}):\n{stderr[-1200:]}")

        dt_tot = time.time() - t_wall0
        sz = os.path.getsize(out_mp4_path)
        if verbose:
            print(f"[Done] Rendered {out_mp4_path} ({sz / 1e6:.2f} MB) in {dt_tot:.2f}s ({total_frames / dt_tot:.1f} fps)!")
        return {
            "mp4_path": out_mp4_path,
            "duration_sec": total_sec,
            "total_frames": total_frames,
            "file_bytes": sz,
            "render_time_sec": dt_tot,
            "render_fps": total_frames / max(1e-6, dt_tot),
        }


# =============================================================================
# 8. INSTANT PAINT MODE & CLI DISPATCH
# =============================================================================

def run_instant_paint(out_dir: str = "./output", seed: int = 2026) -> tuple[str, str]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    CW, CH = 1120, 640
    cmds = build_alpenglow_masterpiece(CW, CH, seed=seed)
    canvas = OilCanvas(CW, CH, seed=42)
    engine = PaintEngine(canvas, seed=777)

    stage_snapshots: dict[int, np.ndarray] = {}
    current_sid = None
    for cmd in cmds:
        if current_sid is not None and cmd.stage_id != current_sid:
            canvas.refresh_lit_region(0, 0, CW, CH)
            stage_snapshots[current_sid] = canvas.get_lit_image_rgb().copy()
            print(f"  [Paint] Stage {current_sid:2d}/10 complete ({time.time() - t0:.2f}s)")
        current_sid = cmd.stage_id
        engine.execute_command_full(cmd, defer_lighting=True)

    canvas.refresh_lit_region(0, 0, CW, CH)
    stage_snapshots[current_sid] = canvas.get_lit_image_rgb().copy()

    hero_path = os.path.join(out_dir, "alpenglow_majesty_masterpiece.png")
    Image.fromarray(stage_snapshots[10], "RGB").save(hero_path)

    # Progression grid layout with PIL
    tw, th = 360, 206
    pad_x, pad_y, top_hdr, lbl_h = 14, 14, 48, 24
    board_w = pad_x + 5 * (tw + pad_x)
    board_h = top_hdr + 2 * (th + lbl_h + pad_y) + pad_y
    board = Image.new("RGB", (board_w, board_h), (21, 19, 17))
    drw = ImageDraw.Draw(board)
    f_hdr = _load_font(FONT_SERIF_BOLD, 20)
    f_lbl = _load_font(FONT_SANS_BOLD, 13)
    drw.text(
        (board_w // 2, top_hdr // 2),
        "10-STAGE PROGRESSION — 'Alpenglow Majesty over Emerald Tarn'",
        font=f_hdr, fill=(247, 239, 224), anchor="mm",
    )
    for sid in range(1, 11):
        row = (sid - 1) // 5
        col = (sid - 1) % 5
        x0 = pad_x + col * (tw + pad_x)
        y0 = top_hdr + row * (th + lbl_h + pad_y)
        thumb = Image.fromarray(stage_snapshots[sid], "RGB").resize((tw, th), Image.Resampling.LANCZOS)
        board.paste(thumb, (x0, y0))
        drw.text((x0 + tw // 2, y0 + th + lbl_h // 2), f"Stage {sid}", font=f_lbl, fill=(240, 232, 216), anchor="mm")

    grid_path = os.path.join(out_dir, "stages_progression_board.png")
    board.save(grid_path)
    print(f"[Paint Done] Saved {hero_path} and {grid_path} in {time.time() - t0:.2f}s")
    return hero_path, grid_path


def main():
    parser = argparse.ArgumentParser(description="Single-File Bob Ross Painting & Video Studio")
    parser.add_argument("--mode", choices=["paint", "video", "both"], default="both")
    parser.add_argument("--duration", type=float, default=750.0, help="Target duration in seconds (e.g. 90 or 750)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--crf", type=int, default=19)
    parser.add_argument("--preset", type=str, default="veryfast")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="./output")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode in ("paint", "both"):
        run_instant_paint(args.out_dir, seed=args.seed)

    if args.mode in ("video", "both"):
        cmds = build_alpenglow_masterpiece(1120, 640, seed=args.seed)
        pipe = BobRossVideoPipeline(canvas_w=1120, canvas_h=640, out_w=1280, out_h=720, fps=args.fps)
        mp4_name = f"alpenglow_paint_thru_{int(round(args.duration))}s.mp4"
        out_mp4 = os.path.join(args.out_dir, mp4_name)
        pipe.render_video(
            cmds,
            out_mp4_path=out_mp4,
            target_duration_sec=args.duration,
            intro_sec=4.0 if args.duration >= 120 else 2.5,
            outro_sec=8.5 if args.duration >= 120 else 4.5,
            crf=args.crf,
            preset=args.preset,
            with_audio=not args.no_audio,
            verbose=True,
        )


if __name__ == "__main__":
    main()

