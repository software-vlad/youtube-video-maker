"""
infographics_lib.py
===================
High-craft procedural OpenCV + PIL vector component library inspired by
"The Infographics Show" channel aesthetic.

Features:
- 2x supersampled BGRA sprite generation with tight-bbox alpha caching
- Fast fixed-point >> 8 alpha compositing (BGR & BGRA Porter-Duff)
- Signature half-face lighting, white outer glow, floating hands, articulated poses
- Animated mouths, blinking eyes, expressive eyebrows & moods
- Day / Sunset / Night office skyline backdrops + 5 animated studio themes
- Isometric money piles, floating bills, office furniture, laptops, server racks, AI core
- Animated bar charts, multi-line area charts, donut charts, stat cards, timelines,
  VS comparison cards, speech bubbles, chapter banners, subtitle bars & transitions
"""

import math
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Fonts & Color Utilities
# ---------------------------------------------------------------------------
FONT_BOLD_PATH = "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf"
FONT_REG_PATH = "/usr/share/fonts/opentype/tlwg/Loma.otf"
_FALLBACK_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_FALLBACK_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

if not os.path.exists(FONT_BOLD_PATH):
    FONT_BOLD_PATH = _FALLBACK_BOLD
if not os.path.exists(FONT_REG_PATH):
    FONT_REG_PATH = _FALLBACK_REG

_FONT_CACHE = {}
_TEXT_SPRITE_CACHE = {}
_SPRITE_CACHE = {}


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    key = (int(size), bool(bold))
    if key not in _FONT_CACHE:
        path = FONT_BOLD_PATH if bold else FONT_REG_PATH
        _FONT_CACHE[key] = ImageFont.truetype(path, max(8, int(size)))
    return _FONT_CACHE[key]


def hex_bgr(hex_str: str):
    s = hex_str.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def hex_rgb(hex_str: str):
    s = hex_str.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def hex_bgra(hex_str: str, alpha: int = 255):
    b, g, r = hex_bgr(hex_str)
    return (b, g, r, alpha)


def scale_color(bgr, factor: float):
    return tuple(int(max(0, min(255, c * factor))) for c in bgr)


def mix_color(bgr1, bgr2, t: float):
    t = clamp(t, 0.0, 1.0)
    return tuple(int(bgr1[i] * (1.0 - t) + bgr2[i] * t) for i in range(3))


# ---------------------------------------------------------------------------
# Easing & Math Functions
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp(t, 0.0, 1.0)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def spring_pop(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    if t == 0.0 or t == 1.0:
        return t
    return 1.0 + math.exp(-7.5 * t) * (-math.cos(14.0 * t))


# ---------------------------------------------------------------------------
# Tight-BBox Sprite Optimization & Ultra-Fast Compositing
# ---------------------------------------------------------------------------
def crop_tight_bgra(sprite_bgra: np.ndarray, pad: int = 2):
    """Crops transparent margin around a BGRA sprite and returns (cropped, ox, oy)."""
    alpha = sprite_bgra[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        return sprite_bgra[:1, :1], 0, 0
    h, w = sprite_bgra.shape[:2]
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    return np.ascontiguousarray(sprite_bgra[y1:y2, x1:x2]), x1, y1


def overlay_bgra(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int,
                 scale: float = 1.0, alpha_mul: float = 1.0, flip_x: bool = False):
    """Fast >> 8 fixed-point alpha composite of BGRA sprite onto BGR or BGRA canvas."""
    if alpha_mul <= 0.005 or src_bgra is None or src_bgra.size == 0:
        return

    if flip_x:
        src_bgra = cv2.flip(src_bgra, 1)

    if abs(scale - 1.0) > 1e-3:
        nh = max(1, int(round(src_bgra.shape[0] * scale)))
        nw = max(1, int(round(src_bgra.shape[1] * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        src_bgra = cv2.resize(src_bgra, (nw, nh), interpolation=interp)

    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(dw, int(x) + sw)
    y2 = min(dh, int(y) + sh)
    if x1 >= x2 or y1 >= y2:
        return

    sx1 = x1 - int(x)
    sy1 = y1 - int(y)
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    roi_src = src_bgra[sy1:sy2, sx1:sx2]
    a_u8 = roi_src[:, :, 3]
    if not np.any(a_u8):
        return

    a16 = a_u8.astype(np.uint16)
    if alpha_mul < 0.999:
        a16 = (a16 * int(round(alpha_mul * 256))) >> 8
    a16 = a16 + (a16 >> 7)  # 255 -> 256
    a16_3 = a16[:, :, None]
    inv = 256 - a16_3
    dst_roi = dst_bgr[y1:y2, x1:x2]

    if dst_bgr.shape[2] == 4:
        # Porter-Duff source-over on BGRA target using uint32 to prevent 256*256 overflow
        out_rgb = (roi_src[:, :, :3].astype(np.uint16) * a16_3 + dst_roi[:, :, :3].astype(np.uint16) * inv) >> 8
        dst_a = dst_roi[:, :, 3].astype(np.uint32)
        dst_a = dst_a + (dst_a >> 7)
        a32 = a16.astype(np.uint32)
        out_a = a32 + ((dst_a * (256 - a32)) >> 8)
        out_a = np.clip(out_a - (out_a >> 8), 0, 255)
        dst_roi[:, :, :3] = out_rgb.astype(np.uint8)
        dst_roi[:, :, 3] = out_a.astype(np.uint8)
    else:
        out = (roi_src[:, :, :3].astype(np.uint16) * a16_3 + dst_roi.astype(np.uint16) * inv) >> 8
        dst_bgr[y1:y2, x1:x2] = out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Vector Primitives (2x / AA)
# ---------------------------------------------------------------------------
def fill_rounded_rect(img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color):
    if w <= 0 or h <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
    x2, y2 = x + w, y + h
    if r == 0:
        cv2.rectangle(img, (x, y), (x2, y2), color, -1, cv2.LINE_AA)
        return
    cv2.rectangle(img, (x + r, y), (x2 - r, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - r, y + r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x + r, y2 - r), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)


def stroke_rounded_rect(img: np.ndarray, x: int, y: int, w: int, h: int, r: int, color, thickness: int = 2):
    if w <= 0 or h <= 0:
        return
    r = max(0, min(r, w // 2, h // 2))
    x2, y2 = x + w, y + h
    cv2.line(img, (x + r, y), (x2 - r, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + r), (x, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    if r > 0:
        cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def fill_poly_aa(img: np.ndarray, pts, color):
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [arr], color, cv2.LINE_AA)


def draw_gradient_rect(img: np.ndarray, x: int, y: int, w: int, h: int,
                       top_bgr, bot_bgr, horizontal: bool = False):
    if w <= 0 or h <= 0:
        return
    if horizontal:
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        grad = (np.array(top_bgr, dtype=np.float32) * (1.0 - t) +
                np.array(bot_bgr, dtype=np.float32) * t).astype(np.uint8)
        grad = np.repeat(grad, h, axis=0)
    else:
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        grad = (np.array(top_bgr, dtype=np.float32) * (1.0 - t) +
                np.array(bot_bgr, dtype=np.float32) * t).astype(np.uint8)
        grad = np.repeat(grad, w, axis=1)
    img[y:y + h, x:x + w, :3] = grad


def add_outer_glow(sprite_bgra: np.ndarray, glow_bgr=(255, 255, 255),
                   radius: int = 7, strength: float = 0.38) -> np.ndarray:
    """Adds signature soft Infographics Show outer glow behind a BGRA sprite."""
    alpha = sprite_bgra[:, :, 3].astype(np.float32) / 255.0
    k = radius * 2 + 1
    dil = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, radius), max(3, radius))))
    blur = cv2.GaussianBlur(dil, (k, k), radius * 0.45)
    glow_a = np.clip(blur * strength, 0.0, 1.0)

    out = np.zeros_like(sprite_bgra)
    glow_rgb = np.zeros_like(sprite_bgra[:, :, :3], dtype=np.float32)
    glow_rgb[:, :] = glow_bgr

    src_a = alpha[:, :, None]
    out_a = src_a + glow_a[:, :, None] * (1.0 - src_a)
    safe_a = np.maximum(out_a, 1e-5)

    out_rgb = (sprite_bgra[:, :, :3].astype(np.float32) * src_a +
               glow_rgb * (glow_a[:, :, None] * (1.0 - src_a))) / safe_a
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    return out


def add_drop_shadow(sprite_bgra: np.ndarray, offset=(0, 8), blur_radius=13, opacity=0.22):
    """Returns new BGRA canvas containing soft drop shadow + original sprite."""
    h, w = sprite_bgra.shape[:2]
    pad = blur_radius * 2 + max(abs(offset[0]), abs(offset[1])) + 4
    cw, ch = w + pad * 2, h + pad * 2

    shad_alpha = np.zeros((ch, cw), dtype=np.float32)
    ox, oy = pad + offset[0], pad + offset[1]
    shad_alpha[oy:oy + h, ox:ox + w] = sprite_bgra[:, :, 3].astype(np.float32) / 255.0
    k = blur_radius * 2 + 1
    shad_alpha = cv2.GaussianBlur(shad_alpha, (k, k), blur_radius * 0.48) * opacity

    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    canvas[:, :, 3] = np.clip(shad_alpha * 255.0, 0, 255).astype(np.uint8)
    overlay_bgra(canvas, sprite_bgra, pad, pad)
    return canvas, pad


# ---------------------------------------------------------------------------
# Crisp Cached PIL Text Rendering
# ---------------------------------------------------------------------------
def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int):
    if not max_width or max_width <= 0:
        return text.split("\n")
    lines = []
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            test = w if not cur else f"{cur} {w}"
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_width or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines or [""]


def render_text_sprite(text: str, font_size: int = 28, color_bgr=(255, 255, 255),
                       bold: bool = True, max_width: int = 0, align: str = 'left',
                       shadow: bool = False, line_spacing: float = 1.22):
    """Renders anti-aliased text to a tight BGRA sprite and caches it."""
    key = (text, int(font_size), tuple(color_bgr), bool(bold), int(max_width), align, bool(shadow), line_spacing)
    if key in _TEXT_SPRITE_CACHE:
        return _TEXT_SPRITE_CACHE[key]

    font = get_font(font_size, bold=bold)
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(dummy)
    lines = _wrap_text(ddraw, text, font, max_width)

    line_h = int(round(font_size * line_spacing))
    widths = []
    for ln in lines:
        bb = ddraw.textbbox((0, 0), ln, font=font)
        widths.append(bb[2] - bb[0])

    tw = max(4, max(widths) + 14)
    th = max(8, len(lines) * line_h + int(font_size * 0.45))

    pil_img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_img)
    r, g, b = int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0])

    for i, ln in enumerate(lines):
        lw = widths[i]
        if align == 'center':
            lx = (tw - lw) // 2
        elif align == 'right':
            lx = tw - lw - 6
        else:
            lx = 4
        ly = i * line_h + 2
        if shadow:
            draw.text((lx + 2, ly + 2), ln, font=font, fill=(0, 0, 0, 140))
        draw.text((lx, ly), ln, font=font, fill=(r, g, b, 255))

    rgba = np.array(pil_img)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    if len(_TEXT_SPRITE_CACHE) > 800:
        _TEXT_SPRITE_CACHE.clear()
    _TEXT_SPRITE_CACHE[key] = bgra
    return bgra


def draw_text(img: np.ndarray, text: str, x: int, y: int, font_size: int = 28,
              color_bgr=(255, 255, 255), bold: bool = True, max_width: int = 0,
              anchor: str = 'topleft', align: str = 'left', shadow: bool = False,
              alpha: float = 1.0):
    if not text or alpha <= 0.01:
        return
    sp = render_text_sprite(text, font_size, color_bgr, bold, max_width, align, shadow)
    sh, sw = sp.shape[:2]
    if anchor == 'center':
        dx, dy = int(x - sw // 2), int(y - sh // 2)
    elif anchor == 'topright':
        dx, dy = int(x - sw), int(y)
    elif anchor == 'midtop':
        dx, dy = int(x - sw // 2), int(y)
    else:
        dx, dy = int(x), int(y)
    overlay_bgra(img, sp, dx, dy, alpha_mul=alpha)


# ---------------------------------------------------------------------------
# Backgrounds: Office Skyline & Studio Infographic Backdrops
# ---------------------------------------------------------------------------
class OfficeSkylineBackground:
    """Signature Infographics Show office room with panoramic window skyline."""
    def __init__(self, w: int = 1280, h: int = 720, style: str = 'day'):
        self.w = w
        self.h = h
        self.style = style
        self.base = self._build_base()

    def _build_base(self) -> np.ndarray:
        w, h = self.w, self.h
        img = np.zeros((h, w, 3), dtype=np.uint8)

        if self.style == 'sunset':
            wall_top, wall_bot = hex_bgr("#645E84"), hex_bgr("#524A70")
            sky_top, sky_bot = hex_bgr("#F97316"), hex_bgr("#FDE047")
            bld_far, bld_near = hex_bgr("#9D5C76"), hex_bgr("#7B486A")
            floor_top, floor_bot = hex_bgr("#3E385C"), hex_bgr("#2B2643")
            frame_col = hex_bgr("#A594B8")
        elif self.style == 'night':
            wall_top, wall_bot = hex_bgr("#1E293B"), hex_bgr("#162032")
            sky_top, sky_bot = hex_bgr("#091124"), hex_bgr("#1D3354")
            bld_far, bld_near = hex_bgr("#12213B"), hex_bgr("#0B162B")
            floor_top, floor_bot = hex_bgr("#162238"), hex_bgr("#0D1524")
            frame_col = hex_bgr("#384E6E")
        else:  # 'day'
            wall_top, wall_bot = hex_bgr("#80B2C8"), hex_bgr("#6FA2BA")
            sky_top, sky_bot = hex_bgr("#7CD8FD"), hex_bgr("#CBEFFE")
            bld_far, bld_near = hex_bgr("#A8D8EA"), hex_bgr("#8DC4DA")
            floor_top, floor_bot = hex_bgr("#4C7EA6"), hex_bgr("#3A6991")
            frame_col = hex_bgr("#C8E6F5")

        floor_y = int(h * 0.68)
        draw_gradient_rect(img, 0, 0, w, floor_y, wall_top, wall_bot)
        draw_gradient_rect(img, 0, floor_y, w, h - floor_y, floor_top, floor_bot)
        cv2.rectangle(img, (0, floor_y - 6), (w, floor_y + 4), scale_color(wall_bot, 0.85), -1)

        wx1, wy1 = int(w * 0.14), int(h * 0.08)
        wx2, wy2 = int(w * 0.86), int(h * 0.62)
        ww, wh = wx2 - wx1, wy2 - wy1

        draw_gradient_rect(img, wx1, wy1, ww, wh, sky_top, sky_bot)

        rng = np.random.default_rng(42)
        if self.style == 'night':
            for _ in range(36):
                sx = int(rng.integers(wx1 + 15, wx2 - 15))
                sy = int(rng.integers(wy1 + 12, wy1 + int(wh * 0.48)))
                cv2.circle(img, (sx, sy), int(rng.integers(1, 3)), (220, 238, 255), -1, cv2.LINE_AA)
        else:
            cloud_col = (248, 252, 255) if self.style == 'day' else hex_bgr("#FED7AA")
            for cx, cy, cr in [(wx1 + int(ww * 0.22), wy1 + 58, 26),
                               (wx1 + int(ww * 0.68), wy1 + 48, 22)]:
                for dx, dy, r in [(-cr, 8, int(cr * 0.72)), (0, 0, cr), (cr, 10, int(cr * 0.68))]:
                    cv2.circle(img, (cx + dx, cy + dy), r, cloud_col, -1, cv2.LINE_AA)

        far_heights = [0.42, 0.56, 0.38, 0.64, 0.48, 0.70, 0.45, 0.58, 0.52, 0.66, 0.44, 0.60, 0.40]
        bw = ww / len(far_heights)
        for i, hf in enumerate(far_heights):
            bx1 = int(wx1 + i * bw)
            bx2 = int(wx1 + (i + 1) * bw) + 1
            by1 = int(wy2 - wh * hf * 0.82)
            cv2.rectangle(img, (bx1, by1), (bx2, wy2), bld_far, -1)

        near_specs = [
            (0.02, 0.08, 0.50), (0.09, 0.16, 0.68), (0.17, 0.24, 0.44),
            (0.25, 0.33, 0.74), (0.34, 0.42, 0.55), (0.43, 0.51, 0.79),
            (0.52, 0.61, 0.49), (0.62, 0.70, 0.67), (0.71, 0.80, 0.58),
            (0.81, 0.90, 0.72), (0.91, 0.99, 0.48),
        ]
        for xf1, xf2, hf in near_specs:
            bx1 = int(wx1 + ww * xf1)
            bx2 = int(wx1 + ww * xf2)
            by1 = int(wy2 - wh * hf * 0.76)
            cv2.rectangle(img, (bx1, by1), (bx2, wy2), bld_near, -1)
            if self.style == 'night':
                for wy_i in range(by1 + 12, wy2 - 14, 18):
                    for wx_i in range(bx1 + 8, bx2 - 10, 14):
                        if rng.random() > 0.45:
                            cv2.rectangle(img, (wx_i, wy_i), (wx_i + 6, wy_i + 9),
                                          hex_bgr("#FDE68A"), -1)

        glass = img.copy()
        poly1 = [(wx1 + int(ww * 0.10), wy1), (wx1 + int(ww * 0.22), wy1),
                 (wx1 + int(ww * 0.08), wy2), (wx1, wy2)]
        poly2 = [(wx1 + int(ww * 0.56), wy1), (wx1 + int(ww * 0.64), wy1),
                 (wx1 + int(ww * 0.48), wy2), (wx1 + int(ww * 0.40), wy2)]
        fill_poly_aa(glass, poly1, (255, 255, 255))
        fill_poly_aa(glass, poly2, (255, 255, 255))
        cv2.addWeighted(glass, 0.14 if self.style != 'night' else 0.05, img,
                        0.86 if self.style != 'night' else 0.95, 0, img)

        cv2.rectangle(img, (wx1 - 6, wy1 - 6), (wx2 + 6, wy2 + 8), frame_col, 10)
        for frac in (0.33, 0.67):
            mx = int(wx1 + ww * frac)
            cv2.line(img, (mx, wy1), (mx, wy2), frame_col, 8)
        cv2.rectangle(img, (wx1 - 16, wy2), (wx2 + 16, wy2 + 14), scale_color(frame_col, 0.92), -1)
        return img

    def render(self, zoom: float = 1.0, pan_x: float = 0.0) -> np.ndarray:
        if abs(zoom - 1.0) < 1e-3 and abs(pan_x) < 0.5:
            return self.base.copy()
        w, h = self.w, self.h
        M = np.array([[zoom, 0.0, (1.0 - zoom) * w * 0.5 + pan_x],
                      [0.0, zoom, (1.0 - zoom) * h * 0.5]], dtype=np.float32)
        return cv2.warpAffine(self.base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class StudioInfographicBackground:
    """Crisp dark or blueprint studio backdrop with subtle radial spotlight & animated bokeh."""
    THEMES = {
        'navy_grid':       ('#0B1426', '#162848', '#38BDF8'),
        'teal_data':       ('#071D26', '#0D3644', '#2DD4BF'),
        'emerald_growth':  ('#071F18', '#0F3B2E', '#34D399'),
        'crimson_alert':   ('#220B14', '#3D1222', '#F87171'),
        'light_blueprint': ('#E0F2FE', '#F8FAFC', '#0284C7'),
    }

    def __init__(self, w: int = 1280, h: int = 720, theme: str = 'navy_grid'):
        self.w = w
        self.h = h
        self.theme = theme
        c_outer, c_inner, c_accent = self.THEMES.get(theme, self.THEMES['navy_grid'])
        self.accent_bgr = hex_bgr(c_accent)
        self.is_light = (theme == 'light_blueprint')
        self.base = self._build_base(hex_bgr(c_outer), hex_bgr(c_inner), self.accent_bgr)
        rng = np.random.default_rng(101)
        self.particles = [(float(rng.uniform(0, w)), float(rng.uniform(0, h)),
                           float(rng.uniform(3, 9)), float(rng.uniform(8, 22)))
                          for _ in range(18)]
        self._bokeh_sprites = {}

    def _build_base(self, c_outer, c_inner, c_accent) -> np.ndarray:
        w, h = self.w, self.h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - w * 0.5) / (w * 0.65)) ** 2 + ((yy - h * 0.45) / (h * 0.65)) ** 2)
        dist = np.clip(dist, 0.0, 1.0)[:, :, None]
        base = (np.array(c_inner, dtype=np.float32) * (1.0 - dist) +
                np.array(c_outer, dtype=np.float32) * dist).astype(np.uint8)

        grid_layer = base.copy()
        step = 48
        grid_col = c_accent if self.is_light else mix_color(c_inner, c_accent, 0.35)
        for gx in range(0, w, step):
            cv2.line(grid_layer, (gx, 0), (gx, h), grid_col, 1)
        for gy in range(0, h, step):
            cv2.line(grid_layer, (0, gy), (w, gy), grid_col, 1)
        cv2.addWeighted(grid_layer, 0.14 if self.is_light else 0.18, base,
                        0.86 if self.is_light else 0.82, 0, base)
        return base

    def _get_bokeh_sprite(self, r_int: int) -> np.ndarray:
        if r_int not in self._bokeh_sprites:
            sz = r_int * 2 + 4
            sp = np.zeros((sz, sz, 4), dtype=np.uint8)
            cv2.circle(sp, (sz // 2, sz // 2), r_int, (*self.accent_bgr, 255), -1, cv2.LINE_AA)
            self._bokeh_sprites[r_int] = sp
        return self._bokeh_sprites[r_int]

    def render(self, t: float = 0.0) -> np.ndarray:
        frame = self.base.copy()
        alpha = 0.09 if self.is_light else 0.11
        for px, py, r, spd in self.particles:
            r_int = int(r)
            sp = self._get_bokeh_sprite(r_int)
            cy = int((py - t * spd) % (self.h + 40)) - 20
            cx = int((px + math.sin(t * 0.6 + py * 0.01) * 14) % self.w)
            overlay_bgra(frame, sp, cx - sp.shape[1] // 2, cy - sp.shape[0] // 2, alpha_mul=alpha)
        return frame


# ---------------------------------------------------------------------------
# Signature Infographics Show Character Rig (2x Supersampled + Glow + Animation)
# ---------------------------------------------------------------------------
CHARACTER_PRESETS = {
    'exec_navy': {
        'skin': '#E39372', 'skin_shade': '#CE7E5E', 'suit': '#38334B', 'shirt': '#F8FAFC',
        'tie': '#38BDF8', 'hair': '#2B2338', 'hair_style': 'wave', 'glasses': False, 'robot': False,
    },
    'ceo_orange': {
        'skin': '#F98533', 'skin_shade': '#E16E1F', 'suit': '#312C29', 'shirt': '#FFFFFF',
        'tie': '#AB0503', 'hair': '#3B2820', 'hair_style': 'slick', 'glasses': False, 'robot': False,
    },
    'analyst_pink': {
        'skin': '#F388A6', 'skin_shade': '#DC6E8E', 'suit': '#5C2B62', 'shirt': '#FDF2F8',
        'tie': '#F472B6', 'hair': '#281C38', 'hair_style': 'bob', 'glasses': False, 'robot': False,
    },
    'professor_mit': {
        'skin': '#E8A88A', 'skin_shade': '#D08D6F', 'suit': '#475569', 'shirt': '#F8FAFC',
        'tie': '#0EA5E9', 'hair': '#CBD5E1', 'hair_style': 'prof', 'glasses': True, 'robot': False,
    },
    'engineer_teal': {
        'skin': '#EAA882', 'skin_shade': '#D28F68', 'suit': '#0F766E', 'shirt': '#ECFDF5',
        'tie': '#34D399', 'hair': '#1E293B', 'hair_style': 'quiff', 'glasses': False, 'robot': False,
    },
    'worker_slate': {
        'skin': '#E29E7C', 'skin_shade': '#C78362', 'suit': '#334155', 'shirt': '#E2E8F0',
        'tie': '#F59E0B', 'hair': '#3F2D24', 'hair_style': 'crop', 'glasses': False, 'robot': False,
    },
    'robot_ai': {
        'skin': '#DCE8F5', 'skin_shade': '#B4C8E0', 'suit': '#1E293B', 'shirt': '#0EA5E9',
        'tie': '#38BDF8', 'hair': '#38BDF8', 'hair_style': 'robot', 'glasses': False, 'robot': True,
    },
}


class InfographicCharacter:
    """
    2x supersampled, white-glowing Infographics Show character with:
    - Split half-face lighting
    - Talking mouth animation, blinking eyes, mood eyebrows
    - Floating circular hands & articulated arm poses
    - Tight sprite caching for high-fps rendering
    """
    def __init__(self, preset: str = 'exec_navy'):
        self.preset = preset
        self.cfg = CHARACTER_PRESETS.get(preset, CHARACTER_PRESETS['exec_navy'])

    def _build_sprite(self, pose: str, mood: str, talking_phase: int, blink: bool, facing_left: bool):
        S = 2  # 2x supersampling
        cw, ch = 300 * S, 460 * S
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        cx = cw // 2
        cfg = self.cfg

        skin = hex_bgra(cfg['skin'])
        skin_sh = hex_bgra(cfg['skin_shade'])
        suit = hex_bgra(cfg['suit'])
        suit_dark = (*scale_color(suit[:3], 0.76), 255)
        suit_light = (*scale_color(suit[:3], 1.18), 255)
        shirt = hex_bgra(cfg['shirt'])
        tie = hex_bgra(cfg['tie'])
        hair = hex_bgra(cfg['hair'])

        # --- Legs & Pants ---
        leg_y = 335 * S
        cv2.line(canvas, (cx - 20 * S, leg_y), (cx - 22 * S, 430 * S), suit_dark, 22 * S, cv2.LINE_AA)
        cv2.line(canvas, (cx + 20 * S, leg_y), (cx + 22 * S, 430 * S), suit_dark, 22 * S, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx - 26 * S, 436 * S), (18 * S, 8 * S), 0, 0, 360, (35, 35, 42, 255), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx + 26 * S, 436 * S), (18 * S, 8 * S), 0, 0, 360, (35, 35, 42, 255), -1, cv2.LINE_AA)

        # --- Tapered Suit Torso ---
        torso_pts = [
            (cx - 56 * S, 202 * S), (cx + 56 * S, 202 * S),
            (cx + 42 * S, 345 * S), (cx - 42 * S, 345 * S)
        ]
        fill_poly_aa(canvas, torso_pts, suit)
        torso_r = [
            (cx, 202 * S), (cx + 56 * S, 202 * S),
            (cx + 42 * S, 345 * S), (cx, 345 * S)
        ]
        fill_poly_aa(canvas, torso_r, suit_dark)

        # White V-neck shirt & tie
        v_pts = [(cx - 22 * S, 200 * S), (cx + 22 * S, 200 * S), (cx, 278 * S)]
        fill_poly_aa(canvas, v_pts, shirt)
        if not cfg['robot']:
            tie_pts = [(cx - 5 * S, 210 * S), (cx + 5 * S, 210 * S),
                       (cx + 8 * S, 266 * S), (cx, 280 * S), (cx - 8 * S, 266 * S)]
            fill_poly_aa(canvas, tie_pts, tie)
            fill_poly_aa(canvas, [(cx - 24 * S, 202 * S), (cx - 34 * S, 232 * S), (cx, 280 * S)], suit_light)
            fill_poly_aa(canvas, [(cx + 24 * S, 202 * S), (cx + 34 * S, 232 * S), (cx, 280 * S)], suit_light)
        else:
            cv2.circle(canvas, (cx, 248 * S), 14 * S, hex_bgra('#38BDF8'), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, 248 * S), 8 * S, (255, 255, 255, 255), -1, cv2.LINE_AA)

        # --- Neck ---
        cv2.rectangle(canvas, (cx - 14 * S, 165 * S), (cx + 14 * S, 208 * S), skin_sh, -1)

        # --- Articulated Arms + Floating Circular Hands ---
        sh_l = (cx - 52 * S, 214 * S)
        sh_r = (cx + 52 * S, 214 * S)
        tp = talking_phase
        osc = int(math.sin(tp * 1.57) * 6 * S)

        if pose == 'explain':
            el_l, hd_l = (cx - 84 * S, 268 * S), (cx - 98 * S, 232 * S + osc)
            el_r, hd_r = (cx + 84 * S, 268 * S), (cx + 98 * S, 228 * S - osc)
        elif pose == 'celebrate':
            el_l, hd_l = (cx - 88 * S, 178 * S), (cx - 98 * S, 118 * S + osc)
            el_r, hd_r = (cx + 88 * S, 178 * S), (cx + 98 * S, 118 * S - osc)
        elif pose == 'point_left':
            el_l, hd_l = (cx - 92 * S, 224 * S), (cx - 134 * S, 212 * S + osc // 2)
            el_r, hd_r = (cx + 68 * S, 275 * S), (cx + 64 * S, 330 * S)
        elif pose == 'point_right':
            el_l, hd_l = (cx - 68 * S, 275 * S), (cx - 64 * S, 330 * S)
            el_r, hd_r = (cx + 92 * S, 224 * S), (cx + 134 * S, 212 * S + osc // 2)
        elif pose == 'point_up':
            el_l, hd_l = (cx - 68 * S, 275 * S), (cx - 64 * S, 330 * S)
            el_r, hd_r = (cx + 88 * S, 190 * S), (cx + 92 * S, 128 * S + osc // 2)
        elif pose == 'shrug':
            el_l, hd_l = (cx - 88 * S, 255 * S), (cx - 108 * S, 218 * S + osc)
            el_r, hd_r = (cx + 88 * S, 255 * S), (cx + 108 * S, 218 * S + osc)
        elif pose == 'phone':
            el_l, hd_l = (cx - 72 * S, 276 * S), (cx - 66 * S, 326 * S)
            el_r, hd_r = (cx + 84 * S, 232 * S), (cx + 62 * S, 160 * S)
        elif pose == 'wave':
            el_l, hd_l = (cx - 66 * S, 276 * S), (cx - 62 * S, 330 * S)
            el_r, hd_r = (cx + 92 * S, 195 * S), (cx + 114 * S + osc, 134 * S)
        else:
            el_l, hd_l = (cx - 70 * S, 274 * S), (cx - 66 * S, 328 * S)
            el_r, hd_r = (cx + 70 * S, 274 * S), (cx + 66 * S, 328 * S)

        cv2.line(canvas, sh_l, el_l, suit, 22 * S, cv2.LINE_AA)
        cv2.line(canvas, el_l, hd_l, suit, 20 * S, cv2.LINE_AA)
        cv2.line(canvas, sh_r, el_r, suit_dark, 22 * S, cv2.LINE_AA)
        cv2.line(canvas, el_r, hd_r, suit_dark, 20 * S, cv2.LINE_AA)

        hand_col_l = skin if not cfg['robot'] else hex_bgra('#38BDF8')
        hand_col_r = skin_sh if not cfg['robot'] else hex_bgra('#0284C7')
        cv2.circle(canvas, hd_l, 15 * S, hand_col_l, -1, cv2.LINE_AA)
        cv2.circle(canvas, hd_r, 15 * S, hand_col_r, -1, cv2.LINE_AA)

        if pose == 'phone':
            fill_rounded_rect(canvas, hd_r[0] - 10 * S, hd_r[1] - 24 * S, 18 * S, 34 * S, 4 * S, (30, 41, 59, 255))
            fill_rounded_rect(canvas, hd_r[0] - 8 * S, hd_r[1] - 21 * S, 14 * S, 26 * S, 2 * S, hex_bgra('#38BDF8'))

        # --- Back Hair Layer (for bob style: angled shoulder-bob behind ears) ---
        head_cy = 114 * S
        if cfg['hair_style'] == 'bob':
            cv2.ellipse(canvas, (cx, head_cy - 18 * S), (56 * S, 44 * S), 0, 180, 360, hair, -1, cv2.LINE_AA)
            fill_poly_aa(canvas, [
                (cx - 56 * S, head_cy - 18 * S), (cx - 64 * S, head_cy + 58 * S),
                (cx - 34 * S, head_cy + 64 * S), (cx - 26 * S, head_cy + 16 * S),
            ], hair)
            fill_poly_aa(canvas, [
                (cx + 56 * S, head_cy - 18 * S), (cx + 64 * S, head_cy + 58 * S),
                (cx + 34 * S, head_cy + 64 * S), (cx + 26 * S, head_cy + 16 * S),
            ], hair)

        # --- Ears ---
        cv2.ellipse(canvas, (cx - 48 * S, head_cy + 4 * S), (10 * S, 15 * S), 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx + 48 * S, head_cy + 4 * S), (10 * S, 15 * S), 0, 0, 360, skin_sh, -1, cv2.LINE_AA)

        # --- Head with Signature Split Half-Face Lighting ---
        head_rx, head_ry = 48 * S, 56 * S
        cv2.ellipse(canvas, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, head_cy), (head_rx, head_ry), 0, -90, 90, skin_sh, -1, cv2.LINE_AA)

        # --- Hair / Robot Visor ---
        hs = cfg['hair_style']
        if hs == 'robot':
            cv2.line(canvas, (cx, 56 * S), (cx, 32 * S), (148, 163, 184, 255), 5 * S, cv2.LINE_AA)
            cv2.circle(canvas, (cx, 28 * S), 8 * S, hex_bgra('#38BDF8'), -1, cv2.LINE_AA)
            fill_rounded_rect(canvas, cx - 38 * S, head_cy - 18 * S, 76 * S, 28 * S, 12 * S, (15, 23, 42, 255))
            eye_col = hex_bgra('#38BDF8') if mood != 'shocked' else hex_bgra('#F43F5E')
            if blink:
                cv2.line(canvas, (cx - 24 * S, head_cy - 4 * S), (cx - 10 * S, head_cy - 4 * S), eye_col, 4 * S, cv2.LINE_AA)
                cv2.line(canvas, (cx + 10 * S, head_cy - 4 * S), (cx + 24 * S, head_cy - 4 * S), eye_col, 4 * S, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx - 18 * S, head_cy - 4 * S), 6 * S, eye_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx + 18 * S, head_cy - 4 * S), 6 * S, eye_col, -1, cv2.LINE_AA)
        else:
            if hs == 'wave':
                cv2.ellipse(canvas, (cx, 66 * S), (50 * S, 24 * S), 0, 175, 365, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx - 12 * S, 54 * S), (36 * S, 18 * S), -10, 0, 360, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx - 44 * S, 92 * S), (9 * S, 22 * S), 0, 0, 360, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx + 44 * S, 92 * S), (9 * S, 22 * S), 0, 0, 360, hair, -1, cv2.LINE_AA)
            elif hs == 'slick':
                cv2.ellipse(canvas, (cx, 66 * S), (49 * S, 22 * S), 0, 180, 360, hair, -1, cv2.LINE_AA)
                fill_poly_aa(canvas, [(cx - 46 * S, 76 * S), (cx - 18 * S, 48 * S),
                                      (cx + 46 * S, 60 * S), (cx + 46 * S, 82 * S)], hair)
            elif hs == 'bob':
                cv2.ellipse(canvas, (cx, 68 * S), (52 * S, 26 * S), 0, 175, 365, hair, -1, cv2.LINE_AA)
                fill_poly_aa(canvas, [(cx - 48 * S, 72 * S), (cx + 10 * S, 56 * S),
                                      (cx + 48 * S, 74 * S), (cx + 22 * S, 84 * S), (cx - 44 * S, 86 * S)], hair)
            elif hs == 'prof':
                cv2.ellipse(canvas, (cx - 38 * S, 86 * S), (14 * S, 22 * S), 0, 0, 360, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx + 38 * S, 86 * S), (14 * S, 22 * S), 0, 0, 360, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx, 62 * S), (38 * S, 16 * S), 0, 180, 360, hair, -1, cv2.LINE_AA)
            elif hs == 'quiff':
                cv2.ellipse(canvas, (cx, 64 * S), (48 * S, 22 * S), 0, 175, 365, hair, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx + 12 * S, 48 * S), (28 * S, 16 * S), 14, 0, 360, hair, -1, cv2.LINE_AA)
            else:
                cv2.ellipse(canvas, (cx, 68 * S), (49 * S, 20 * S), 0, 180, 360, hair, -1, cv2.LINE_AA)

            eye_y = head_cy - 2 * S
            ex_l, ex_r = cx - 18 * S, cx + 18 * S
            if blink:
                cv2.line(canvas, (ex_l - 6 * S, eye_y), (ex_l + 6 * S, eye_y), (35, 30, 40, 255), 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_r - 6 * S, eye_y), (ex_r + 6 * S, eye_y), (35, 30, 40, 255), 3 * S, cv2.LINE_AA)
            else:
                er = 6 * S if mood == 'shocked' else 5 * S
                cv2.circle(canvas, (ex_l, eye_y), er, (255, 255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (ex_r, eye_y), er, (255, 255, 255, 255), -1, cv2.LINE_AA)
                pr = 3 * S
                cv2.circle(canvas, (ex_l + 1 * S, eye_y), pr, (30, 32, 48, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (ex_r + 1 * S, eye_y), pr, (30, 32, 48, 255), -1, cv2.LINE_AA)

            by = eye_y - 14 * S
            brow_col = (40, 34, 48, 255) if hs != 'prof' else (100, 116, 139, 255)
            if mood in ('worried', 'shocked'):
                cv2.line(canvas, (ex_l - 7 * S, by + 3 * S), (ex_l + 7 * S, by - 3 * S), brow_col, 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_r - 7 * S, by - 3 * S), (ex_r + 7 * S, by + 3 * S), brow_col, 3 * S, cv2.LINE_AA)
            elif mood == 'determined':
                cv2.line(canvas, (ex_l - 7 * S, by - 2 * S), (ex_l + 7 * S, by + 3 * S), brow_col, 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_r - 7 * S, by + 3 * S), (ex_r + 7 * S, by - 2 * S), brow_col, 3 * S, cv2.LINE_AA)
            elif mood == 'smug':
                cv2.line(canvas, (ex_l - 7 * S, by), (ex_l + 7 * S, by), brow_col, 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_r - 7 * S, by - 4 * S), (ex_r + 7 * S, by - 2 * S), brow_col, 3 * S, cv2.LINE_AA)
            else:
                cv2.line(canvas, (ex_l - 7 * S, by), (ex_l + 7 * S, by), brow_col, 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_r - 7 * S, by), (ex_r + 7 * S, by), brow_col, 3 * S, cv2.LINE_AA)

            if cfg['glasses']:
                g_col = (30, 41, 59, 255)
                cv2.circle(canvas, (ex_l, eye_y), 12 * S, g_col, 3 * S, cv2.LINE_AA)
                cv2.circle(canvas, (ex_r, eye_y), 12 * S, g_col, 3 * S, cv2.LINE_AA)
                cv2.line(canvas, (ex_l + 12 * S, eye_y), (ex_r - 12 * S, eye_y), g_col, 3 * S, cv2.LINE_AA)

        # --- Nose & Animated Talking Mouth ---
        cv2.line(canvas, (cx, head_cy + 2 * S), (cx - 2 * S, head_cy + 14 * S), skin_sh, 3 * S, cv2.LINE_AA)
        my = head_cy + 29 * S
        m_col = (60, 26, 36, 255)
        if cfg['robot']:
            bars = [2, 6, 10, 4][talking_phase % 4]
            cv2.line(canvas, (cx - 14 * S, my), (cx + 14 * S, my), hex_bgra('#38BDF8'), max(2, bars) * S, cv2.LINE_AA)
        elif talking_phase > 0:
            if talking_phase == 1:
                cv2.ellipse(canvas, (cx, my), (9 * S, 6 * S), 0, 0, 360, m_col, -1, cv2.LINE_AA)
            elif talking_phase == 2:
                cv2.ellipse(canvas, (cx, my - 2 * S), (14 * S, 10 * S), 0, 0, 180, m_col, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx, my - 2 * S), (11 * S, 4 * S), 0, 0, 180, (255, 255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.ellipse(canvas, (cx, my), (7 * S, 8 * S), 0, 0, 360, m_col, -1, cv2.LINE_AA)
        else:
            if mood in ('happy', 'smug'):
                cv2.ellipse(canvas, (cx, my - 4 * S), (13 * S, 7 * S), 0, 15, 165, (70, 30, 35, 255), 3 * S, cv2.LINE_AA)
            elif mood == 'worried':
                cv2.ellipse(canvas, (cx, my + 5 * S), (11 * S, 6 * S), 0, 195, 345, (70, 30, 35, 255), 3 * S, cv2.LINE_AA)
            elif mood == 'shocked':
                cv2.ellipse(canvas, (cx, my), (8 * S, 9 * S), 0, 0, 360, m_col, -1, cv2.LINE_AA)
            else:
                cv2.line(canvas, (cx - 10 * S, my), (cx + 10 * S, my), (70, 30, 35, 255), 3 * S, cv2.LINE_AA)

        small = cv2.resize(canvas, (300, 460), interpolation=cv2.INTER_AREA)
        if facing_left:
            small = cv2.flip(small, 1)
        glowed = add_outer_glow(small, (255, 255, 255), radius=7, strength=0.38)
        cropped, ox, oy = crop_tight_bgra(glowed, pad=2)
        return cropped, ox - 150, oy - 440

    def draw(self, dst_bgr: np.ndarray, cx: int, bottom_y: int, scale: float = 1.0,
             t: float = 0.0, pose: str = 'idle', mood: str = 'neutral',
             talking: bool = False, facing_left: bool = False, clip_y_bottom: int = 0):
        blink = (t % 3.2) > 3.05
        tp = (1 + (int(t * 8.0) % 3)) if talking else 0

        key = (self.preset, pose, mood, tp, blink, facing_left)
        if key not in _SPRITE_CACHE:
            if len(_SPRITE_CACHE) > 400:
                _SPRITE_CACHE.clear()
            _SPRITE_CACHE[key] = self._build_sprite(pose, mood, tp, blink, facing_left)

        sp, rel_x, rel_y = _SPRITE_CACHE[key]
        bob = int(round(math.sin(t * 2.6 + (0.0 if facing_left else 1.1)) * 2.5 * scale))
        dx = int(round(cx + rel_x * scale))
        dy = int(round(bottom_y + rel_y * scale)) + bob

        if clip_y_bottom > 0:
            scaled_h = int(round(sp.shape[0] * scale))
            if dy + scaled_h > clip_y_bottom:
                max_h_src = int(round((clip_y_bottom - dy) / max(1e-3, scale)))
                if max_h_src <= 1:
                    return
                sp = sp[:max_h_src, :, :]

        overlay_bgra(dst_bgr, sp, dx, dy, scale=scale)


# ---------------------------------------------------------------------------
# Props: Isometric Money Piles, Office Furniture, Server Rack, AI Core
# ---------------------------------------------------------------------------
def _make_bill_bundle_sprite():
    key = 'bill_bundle_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 96 * S, 64 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    top_pts = [(48 * S, 6 * S), (90 * S, 20 * S), (48 * S, 34 * S), (6 * S, 20 * S)]
    fill_poly_aa(c, top_pts, hex_bgra('#A0D053'))
    left_pts = [(6 * S, 20 * S), (48 * S, 34 * S), (48 * S, 54 * S), (6 * S, 40 * S)]
    right_pts = [(48 * S, 34 * S), (90 * S, 20 * S), (90 * S, 40 * S), (48 * S, 54 * S)]
    fill_poly_aa(c, left_pts, hex_bgra('#64AC4E'))
    fill_poly_aa(c, right_pts, hex_bgra('#4C8E3C'))

    inner_pts = [(48 * S, 11 * S), (78 * S, 20 * S), (48 * S, 29 * S), (18 * S, 20 * S)]
    cv2.polylines(c, [np.array(inner_pts, dtype=np.int32)], True, (245, 255, 245, 210), 2 * S, cv2.LINE_AA)
    wrap_top = [(35 * S, 10 * S), (45 * S, 7 * S), (61 * S, 29 * S), (51 * S, 33 * S)]
    fill_poly_aa(c, wrap_top, (248, 250, 252, 255))
    wrap_side = [(51 * S, 33 * S), (61 * S, 29 * S), (61 * S, 49 * S), (51 * S, 53 * S)]
    fill_poly_aa(c, wrap_side, (226, 232, 240, 255))
    for dy in (27, 33, 39):
        cv2.line(c, (8 * S, dy * S), (46 * S, (dy + 13) * S), hex_bgra('#478937'), 1 * S, cv2.LINE_AA)

    sp = cv2.resize(c, (96, 64), interpolation=cv2.INTER_AREA)
    cropped, ox, oy = crop_tight_bgra(sp, pad=1)
    _SPRITE_CACHE[key] = (cropped, ox - 48, oy - 32)
    return _SPRITE_CACHE[key]


def draw_money_pile(dst_bgr: np.ndarray, cx: int, bottom_y: int, scale: float = 1.0, progress: float = 1.0):
    """Draws an animated pyramid of isometric green dollar bill stacks."""
    p = clamp(progress, 0.0, 1.0)
    if p <= 0.01:
        return
    sp, ox, oy = _make_bill_bundle_sprite()
    stacks = [
        (-54, -18), (0, -18), (54, -18),
        (-28, -32), (28, -32),
        (-54, -40), (0, -40), (54, -40),
        (-28, -54), (28, -54),
        (0, -68), (0, -86),
    ]
    total = len(stacks)
    for idx, (sdx, sdy) in enumerate(stacks):
        t_i = clamp((p * (total + 1.8) - idx) / 1.8, 0.0, 1.0)
        if t_i <= 0.01:
            continue
        pop = ease_out_back(t_i)
        drop = int((1.0 - ease_out_cubic(t_i)) * 42 * scale)
        x = int(round(cx + (sdx + ox) * scale))
        y = int(round(bottom_y + (sdy + oy) * scale)) - drop
        overlay_bgra(dst_bgr, sp, x, y, scale=scale * (0.85 + 0.15 * pop), alpha_mul=clamp(t_i * 1.4))


def draw_floating_bills(dst_bgr: np.ndarray, t: float, count: int = 8,
                        area=(180, 120, 1100, 560), alpha: float = 0.65):
    """Draws gentle drifting green dollar notes in the air for celebratory scenes."""
    sp, _, _ = _make_bill_bundle_sprite()
    ax1, ay1, ax2, ay2 = area
    aw, ah = ax2 - ax1, ay2 - ay1
    for i in range(count):
        seed = i * 1.73 + 0.4
        px = ax1 + int(((i + 0.5) / count) * aw + math.sin(t * 1.2 + seed) * 28)
        py = ay1 + int(((t * 38 + i * 79) % ah))
        sc = 0.36 + 0.08 * math.sin(seed)
        overlay_bgra(dst_bgr, sp, px, py, scale=sc, alpha_mul=alpha)


def get_office_desk_sprite():
    key = 'office_desk_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 620 * S, 240 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.line(c, (55 * S, 55 * S), (32 * S, 222 * S), hex_bgra('#6C8FA3'), 12 * S, cv2.LINE_AA)
    cv2.line(c, (565 * S, 55 * S), (588 * S, 222 * S), hex_bgra('#6C8FA3'), 12 * S, cv2.LINE_AA)
    fill_rounded_rect(c, 50 * S, 48 * S, 520 * S, 130 * S, 8 * S, hex_bgra('#B7E2F3'))
    fill_rounded_rect(c, 50 * S, 48 * S, 520 * S, 18 * S, 4 * S, hex_bgra('#92C5DA'))
    top_pts = [(18 * S, 36 * S), (602 * S, 36 * S), (584 * S, 12 * S), (36 * S, 12 * S)]
    fill_poly_aa(c, top_pts, hex_bgra('#E4F4FB'))
    fill_rounded_rect(c, 16 * S, 34 * S, 588 * S, 16 * S, 4 * S, hex_bgra('#CBE7F4'))
    sp = cv2.resize(c, (620, 240), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_exec_chair_sprite():
    key = 'exec_chair_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 190 * S, 250 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    leather = hex_bgra('#595355')
    highlight = hex_bgra('#746D70')
    chrome = hex_bgra('#94A3B8')
    cv2.line(c, (95 * S, 165 * S), (95 * S, 222 * S), chrome, 10 * S, cv2.LINE_AA)
    for dx in (-42, -16, 16, 42):
        cv2.line(c, (95 * S, 222 * S), ((95 + dx) * S, 236 * S), chrome, 6 * S, cv2.LINE_AA)
        cv2.circle(c, ((95 + dx) * S, 238 * S), 5 * S, (40, 40, 46, 255), -1, cv2.LINE_AA)
    fill_rounded_rect(c, 48 * S, 20 * S, 94 * S, 130 * S, 24 * S, leather)
    for ry in (54, 86, 118):
        cv2.line(c, (58 * S, ry * S), (132 * S, ry * S), highlight, 4 * S, cv2.LINE_AA)
    fill_rounded_rect(c, 36 * S, 144 * S, 118 * S, 24 * S, 10 * S, highlight)
    stroke_rounded_rect(c, 32 * S, 104 * S, 20 * S, 48 * S, 8 * S, chrome, 6 * S)
    stroke_rounded_rect(c, 138 * S, 104 * S, 20 * S, 48 * S, 8 * S, chrome, 6 * S)
    sp = cv2.resize(c, (190, 250), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_ficus_plant_sprite():
    key = 'ficus_plant_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 150 * S, 230 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    pot_pts = [(45 * S, 152 * S), (105 * S, 152 * S), (95 * S, 218 * S), (55 * S, 218 * S)]
    fill_poly_aa(c, pot_pts, hex_bgra('#D97757'))
    fill_rounded_rect(c, 40 * S, 144 * S, 70 * S, 14 * S, 5 * S, hex_bgra('#E88B6D'))
    cv2.line(c, (75 * S, 148 * S), (75 * S, 68 * S), hex_bgra('#7C5840'), 6 * S, cv2.LINE_AA)
    leaves = [
        (52, 110, 24, '#3FA338'), (98, 108, 24, '#3FA338'),
        (46, 76, 22, '#4DB844'), (104, 74, 22, '#4DB844'),
        (75, 92, 28, '#5DC64B'), (75, 52, 26, '#71D85E'),
    ]
    for lx, ly, lr, col in leaves:
        cv2.circle(c, (lx * S, ly * S), lr * S, hex_bgra(col), -1, cv2.LINE_AA)
    sp = cv2.resize(c, (150, 230), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_desk_lamp_sprite():
    key = 'desk_lamp_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 110 * S, 140 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(c, 22 * S, 122 * S, 48 * S, 10 * S, 4 * S, hex_bgra('#334155'))
    cv2.line(c, (44 * S, 122 * S), (26 * S, 68 * S), hex_bgra('#64748B'), 6 * S, cv2.LINE_AA)
    cv2.line(c, (26 * S, 68 * S), (68 * S, 36 * S), hex_bgra('#64748B'), 6 * S, cv2.LINE_AA)
    fill_poly_aa(c, [(58 * S, 24 * S), (96 * S, 42 * S), (82 * S, 56 * S), (50 * S, 40 * S)], hex_bgra('#38BDF8'))
    cv2.circle(c, (82 * S, 52 * S), 7 * S, hex_bgra('#FDE047'), -1, cv2.LINE_AA)
    sp = cv2.resize(c, (110, 140), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_desk_cactus_sprite():
    key = 'desk_cactus_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 70 * S, 90 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    fill_poly_aa(c, [(18 * S, 52 * S), (52 * S, 52 * S), (46 * S, 82 * S), (24 * S, 82 * S)], hex_bgra('#F59E0B'))
    fill_rounded_rect(c, 15 * S, 48 * S, 40 * S, 8 * S, 3 * S, hex_bgra('#FBBF24'))
    fill_rounded_rect(c, 28 * S, 16 * S, 14 * S, 36 * S, 7 * S, hex_bgra('#34D399'))
    fill_rounded_rect(c, 16 * S, 26 * S, 12 * S, 18 * S, 5 * S, hex_bgra('#10B981'))
    fill_rounded_rect(c, 42 * S, 24 * S, 12 * S, 20 * S, 5 * S, hex_bgra('#10B981'))
    sp = cv2.resize(c, (70, 90), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_filing_cabinet_sprite():
    key = 'filing_cab_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 110 * S, 175 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(c, 10 * S, 10 * S, 90 * S, 156 * S, 8 * S, hex_bgra('#64748B'))
    for dy in (20, 68, 116):
        fill_rounded_rect(c, 18 * S, dy * S, 74 * S, 40 * S, 4 * S, hex_bgra('#94A3B8'))
        fill_rounded_rect(c, 42 * S, (dy + 16) * S, 26 * S, 6 * S, 2 * S, hex_bgra('#E2E8F0'))
    sp = cv2.resize(c, (110, 175), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_trash_bin_sprite():
    key = 'trash_bin_v2'
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 64 * S, 76 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    fill_poly_aa(c, [(12 * S, 14 * S), (52 * S, 14 * S), (46 * S, 68 * S), (18 * S, 68 * S)], hex_bgra('#475569'))
    fill_rounded_rect(c, 9 * S, 10 * S, 46 * S, 8 * S, 4 * S, hex_bgra('#64748B'))
    sp = cv2.resize(c, (64, 76), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def get_laptop_sprite(screen_hex: str = '#38BDF8'):
    key = ('laptop_v2', screen_hex)
    if key in _SPRITE_CACHE:
        return _SPRITE_CACHE[key]
    S = 2
    w, h = 150 * S, 110 * S
    c = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(c, 22 * S, 10 * S, 106 * S, 72 * S, 8 * S, hex_bgra('#1E293B'))
    fill_rounded_rect(c, 28 * S, 16 * S, 94 * S, 58 * S, 4 * S, hex_bgra(screen_hex))
    for i, bh in enumerate((18, 30, 24, 42)):
        fill_rounded_rect(c, (38 + i * 20) * S, (66 - bh) * S, 12 * S, bh * S, 2 * S, (255, 255, 255, 210))
    fill_poly_aa(c, [(10 * S, 84 * S), (140 * S, 84 * S), (148 * S, 98 * S), (2 * S, 98 * S)], hex_bgra('#94A3B8'))
    sp = cv2.resize(c, (150, 110), interpolation=cv2.INTER_AREA)
    _SPRITE_CACHE[key] = sp
    return sp


def draw_server_rack(dst_bgr: np.ndarray, x: int, y: int, w: int = 100, h: int = 230,
                     t: float = 0.0, accent: str = '#38BDF8'):
    card = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(card, 0, 0, w, h, 10, (*hex_bgr('#0F172A'), 245))
    stroke_rounded_rect(card, 0, 0, w, h, 10, (*hex_bgr('#334155'), 255), 2)
    accent_bgra = hex_bgra(accent)
    blades = max(3, (h - 24) // 34)
    for i in range(blades):
        by = 12 + i * 32
        fill_rounded_rect(card, 10, by, w - 20, 24, 4, (*hex_bgr('#1E293B'), 255))
        blink = math.sin(t * 4.5 + i * 1.3) > -0.2
        led_col = accent_bgra if blink else hex_bgra('#334155')
        cv2.circle(card, (20, by + 12), 4, led_col, -1, cv2.LINE_AA)
        bar_w = int((w - 50) * (0.4 + 0.55 * abs(math.sin(t * 2.2 + i * 0.9))))
        fill_rounded_rect(card, 32, by + 9, bar_w, 6, 3, accent_bgra)
    overlay_bgra(dst_bgr, card, x, y)


def draw_ai_core(dst_bgr: np.ndarray, cx: int, cy: int, radius: int = 58,
                 t: float = 0.0, progress: float = 1.0):
    p = ease_out_back(clamp(progress, 0.0, 1.0))
    r = int(radius * p)
    if r < 8:
        return
    # Local ROI glow instead of full-frame copy
    gr = int(r * 1.25) + 2
    x1, y1 = max(0, cx - gr), max(0, cy - gr)
    x2, y2 = min(dst_bgr.shape[1], cx + gr), min(dst_bgr.shape[0], cy + gr)
    if x2 > x1 and y2 > y1:
        roi = dst_bgr[y1:y2, x1:x2]
        ov = roi.copy()
        cv2.circle(ov, (cx - x1, cy - y1), int(r * 1.25), hex_bgr('#38BDF8'), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.14, roi, 0.86, 0, roi)

    ang1 = int((t * 55) % 360)
    ang2 = int((-t * 80) % 360)
    cv2.ellipse(dst_bgr, (cx, cy), (r, r), ang1, 0, 110, hex_bgr('#38BDF8'), 3, cv2.LINE_AA)
    cv2.ellipse(dst_bgr, (cx, cy), (r, r), ang1, 180, 290, hex_bgr('#34D399'), 3, cv2.LINE_AA)
    cv2.ellipse(dst_bgr, (cx, cy), (int(r * 0.72), int(r * 0.72)), ang2, 30, 160, hex_bgr('#A78BFA'), 3, cv2.LINE_AA)
    cv2.ellipse(dst_bgr, (cx, cy), (int(r * 0.72), int(r * 0.72)), ang2, 210, 340, hex_bgr('#38BDF8'), 3, cv2.LINE_AA)

    for k in range(3):
        theta = t * 1.8 + k * 2.094
        nx = int(cx + math.cos(theta) * r)
        ny = int(cy + math.sin(theta) * r)
        cv2.circle(dst_bgr, (nx, ny), 5, (255, 255, 255), -1, cv2.LINE_AA)

    pr = int(r * (0.40 + 0.04 * math.sin(t * 4.5)))
    cv2.circle(dst_bgr, (cx, cy), pr, hex_bgr('#0EA5E9'), -1, cv2.LINE_AA)
    cv2.circle(dst_bgr, (cx, cy), max(4, pr // 2), (240, 253, 255), -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# UI & Data Visualization Widgets
# ---------------------------------------------------------------------------
def draw_speech_bubble(dst_bgr: np.ndarray, text: str, x: int, y: int,
                       w: int = 500, h: int = 100, tail_dir: str = 'bottom_left',
                       tail_x_frac: float = 0.15, font_size: int = 30,
                       bg_hex: str = '#FAFAFA', text_hex: str = '#212250',
                       progress: float = 1.0):
    p = clamp(progress, 0.0, 1.0)
    if p <= 0.02:
        return
    pop = spring_pop(p)
    key = ('bubble_v2', text, w, h, tail_dir, round(tail_x_frac, 2), font_size, bg_hex, text_hex)
    if key not in _SPRITE_CACHE:
        if len(_SPRITE_CACHE) > 400:
            _SPRITE_CACHE.clear()
        tail_h = 28
        ch = h + tail_h + 10
        b = np.zeros((ch, w, 4), dtype=np.uint8)
        bg = hex_bgra(bg_hex)
        fill_rounded_rect(b, 0, 0, w, h, 20, bg)
        tx = max(28, min(w - 28, int(clamp(tail_x_frac, 0.06, 0.94) * w)))
        if tail_dir == 'bottom_left':
            pts = [(tx - 16, h - 4), (tx + 18, h - 4), (tx - 24, h + tail_h)]
        else:
            pts = [(tx - 18, h - 4), (tx + 16, h - 4), (tx + 24, h + tail_h)]
        fill_poly_aa(b, pts, bg)
        tsp = render_text_sprite(text, font_size=font_size, color_bgr=hex_bgr(text_hex),
                                 bold=True, max_width=w - 44, align='center')
        th, tw = tsp.shape[:2]
        overlay_bgra(b, tsp, (w - tw) // 2, (h - th) // 2)
        shad, pad = add_drop_shadow(b, offset=(0, 6), blur_radius=10, opacity=0.20)
        _SPRITE_CACHE[key] = (shad, pad)

    sp, pad = _SPRITE_CACHE[key]
    sc = 0.85 + 0.15 * pop
    dx = int(x - pad * sc + (1.0 - sc) * (w * 0.5))
    dy = int(y - pad * sc + (1.0 - sc) * (h * 0.5))
    overlay_bgra(dst_bgr, sp, dx, dy, scale=sc, alpha_mul=clamp(p * 2.0))


def draw_subtitle_bar(dst_bgr: np.ndarray, text: str):
    if not text:
        return
    dh, dw = dst_bgr.shape[:2]
    tsp = render_text_sprite(text, font_size=22, color_bgr=(248, 250, 252),
                             bold=True, max_width=dw - 140, align='center')
    th, tw = tsp.shape[:2]
    bw = min(dw - 60, tw + 56)
    bh = th + 20
    bx = (dw - bw) // 2
    by = dh - bh - 16
    bar = np.zeros((bh, bw, 4), dtype=np.uint8)
    fill_rounded_rect(bar, 0, 0, bw, bh, 14, (*hex_bgr('#0B1221'), 218))
    stroke_rounded_rect(bar, 0, 0, bw, bh, 14, (*hex_bgr('#334155'), 190), 1)
    overlay_bgra(bar, tsp, (bw - tw) // 2, (bh - th) // 2)
    overlay_bgra(dst_bgr, bar, bx, by)


def draw_chapter_banner(dst_bgr: np.ndarray, num: int, title: str, subtitle: str,
                        progress: float = 1.0, accent: str = '#38BDF8'):
    dh, dw = dst_bgr.shape[:2]
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    ac_bgr = hex_bgr(accent)

    badge_w, badge_h = 200, 40
    badge = np.zeros((badge_h, badge_w, 4), dtype=np.uint8)
    fill_rounded_rect(badge, 0, 0, badge_w, badge_h, 20, (*ac_bgr, 240))
    overlay_bgra(dst_bgr, badge, dw // 2 - badge_w // 2, int(205 + (1 - p) * 20), alpha_mul=p)
    draw_text(dst_bgr, f"PART {num:02d}", dw // 2, int(225 + (1 - p) * 20),
              font_size=20, color_bgr=(11, 18, 33), bold=True, anchor='center', alpha=p)

    line_w = int(340 * p)
    if line_w > 4:
        cv2.line(dst_bgr, (dw // 2 - line_w // 2, 268), (dw // 2 + line_w // 2, 268), ac_bgr, 4, cv2.LINE_AA)

    draw_text(dst_bgr, title, dw // 2, int(332 + (1 - p) * 28), font_size=56,
              color_bgr=(255, 255, 255), bold=True, anchor='center', shadow=True, alpha=p)
    draw_text(dst_bgr, subtitle, dw // 2, int(410 + (1 - p) * 28), font_size=26,
              color_bgr=(203, 213, 225), bold=False, anchor='center', alpha=p)


def draw_stat_card(dst_bgr: np.ndarray, x: int, y: int, w: int, h: int,
                   label: str, value: float, prefix: str = '', suffix: str = '',
                   decimals: int = 0, accent: str = '#38BDF8', trend: str = '',
                   progress: float = 1.0):
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    if p <= 0.02:
        return
    card = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(card, 0, 0, w, h, 16, (*hex_bgr('#132238'), 242))
    stroke_rounded_rect(card, 0, 0, w, h, 16, (*hex_bgr('#294063'), 220), 2)
    fill_rounded_rect(card, 18, 0, w - 36, 5, 2, hex_bgra(accent))
    overlay_bgra(dst_bgr, card, x, y, alpha_mul=clamp(p * 1.6))

    cur_val = value * p
    num_str = f"{cur_val:.{decimals}f}" if decimals > 0 else f"{int(round(cur_val)):,}"
    big_txt = f"{prefix}{num_str}{suffix}"
    compact = (h < 135)
    lbl_sz = 16 if compact else 18
    val_sz = 32 if compact else 44
    val_y = y + (36 if compact else 50)
    draw_text(dst_bgr, label, x + 20, y + (14 if compact else 18), font_size=lbl_sz,
              color_bgr=(175, 195, 220), bold=False, alpha=p)
    draw_text(dst_bgr, big_txt, x + 20, val_y, font_size=val_sz,
              color_bgr=(255, 255, 255), bold=True, alpha=p)

    if trend:
        tr_col = hex_bgr(accent)
        pill_h = 24 if compact else 28
        pill_w = min(w - 40, len(trend) * 10 + 26)
        pill = np.zeros((pill_h, pill_w, 4), dtype=np.uint8)
        fill_rounded_rect(pill, 0, 0, pill_w, pill_h, pill_h // 2, (*tr_col, 48))
        py_off = y + h - (32 if compact else 42)
        overlay_bgra(dst_bgr, pill, x + 20, py_off, alpha_mul=p)
        draw_text(dst_bgr, trend, x + 32, py_off + (3 if compact else 4),
                  font_size=14 if compact else 15, color_bgr=tr_col, bold=True, alpha=p)


def draw_bar_chart(dst_bgr: np.ndarray, x: int, y: int, w: int, h: int,
                   labels, values, title: str = '', unit: str = '',
                   progress: float = 1.0, highlight_idx: int = -1, colors=None):
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    card = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(card, 0, 0, w, h, 18, (*hex_bgr('#132238'), 242))
    stroke_rounded_rect(card, 0, 0, w, h, 18, (*hex_bgr('#294063'), 220), 2)
    overlay_bgra(dst_bgr, card, x, y)

    if title:
        draw_text(dst_bgr, title, x + 26, y + 20, font_size=24, color_bgr=(245, 248, 255), bold=True)

    pad_l, pad_r, pad_t, pad_b = 42, 28, 76, 56
    px1, py1 = x + pad_l, y + pad_t
    px2, py2 = x + w - pad_r, y + h - pad_b
    pw, ph = px2 - px1, py2 - py1

    max_v = max(values) * 1.15 if values else 100.0
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = int(py2 - ph * frac)
        cv2.line(dst_bgr, (px1, gy), (px2, gy), hex_bgr('#243B5C'), 1, cv2.LINE_AA)
    cv2.line(dst_bgr, (px1, py2), (px2, py2), hex_bgr('#47648A'), 2, cv2.LINE_AA)

    n = len(values)
    slot = pw / max(1, n)
    bar_w = max(16, int(slot * 0.54))
    for i, (lbl, val) in enumerate(zip(labels, values)):
        bx = int(px1 + i * slot + (slot - bar_w) * 0.5)
        bh = int((val / max_v) * ph * p)
        by = py2 - bh
        if colors and i < len(colors):
            col = hex_bgr(colors[i])
        elif i == highlight_idx:
            col = hex_bgr('#34D399')
        else:
            col = hex_bgr('#38BDF8')

        if bh > 4:
            bar_sp = np.zeros((bh, bar_w, 4), dtype=np.uint8)
            fill_rounded_rect(bar_sp, 0, 0, bar_w, bh, min(10, bar_w // 2), (*col, 255))
            overlay_bgra(dst_bgr, bar_sp, bx, by)
            val_txt = f"{int(round(val * p))}{unit}"
            draw_text(dst_bgr, val_txt, bx + bar_w // 2, by - 28, font_size=18,
                      color_bgr=(245, 248, 255), bold=True, anchor='midtop', alpha=clamp(p * 1.5))

        draw_text(dst_bgr, lbl, bx + bar_w // 2, py2 + 12, font_size=17,
                  color_bgr=(190, 208, 230), bold=True, anchor='midtop')


def draw_line_chart(dst_bgr: np.ndarray, x: int, y: int, w: int, h: int,
                    x_labels, series_list, title: str = '', unit: str = '',
                    progress: float = 1.0):
    p = clamp(progress, 0.0, 1.0)
    card = np.zeros((h, w, 4), dtype=np.uint8)
    fill_rounded_rect(card, 0, 0, w, h, 18, (*hex_bgr('#132238'), 242))
    stroke_rounded_rect(card, 0, 0, w, h, 18, (*hex_bgr('#294063'), 220), 2)
    overlay_bgra(dst_bgr, card, x, y)

    if title:
        draw_text(dst_bgr, title, x + 26, y + 18, font_size=23, color_bgr=(245, 248, 255), bold=True)

    # Clean legend row right below title (zero overlap with long titles)
    lx = x + 32
    ly_leg = y + 58 if title else y + 24
    for s in series_list:
        col = hex_bgr(s['color'])
        cv2.circle(dst_bgr, (lx, ly_leg), 6, col, -1, cv2.LINE_AA)
        tsp = render_text_sprite(s['name'], font_size=16, color_bgr=(220, 232, 248), bold=True)
        overlay_bgra(dst_bgr, tsp, lx + 12, ly_leg - 12)
        lx += tsp.shape[1] + 34

    pad_l, pad_r, pad_t, pad_b = 58, 46, 94 if title else 62, 54
    px1, py1 = x + pad_l, y + pad_t
    px2, py2 = x + w - pad_r, y + h - pad_b
    pw, ph = px2 - px1, py2 - py1

    all_vals = [v for s in series_list for v in s['values']]
    vmin = min(all_vals) * 0.90
    vmax = max(all_vals) * 1.08
    span = max(1e-3, vmax - vmin)

    for frac in (0.0, 0.33, 0.67, 1.0):
        gy = int(py2 - ph * frac)
        cv2.line(dst_bgr, (px1, gy), (px2, gy), hex_bgr('#243B5C'), 1, cv2.LINE_AA)
        yv = int(round(vmin + span * frac))
        draw_text(dst_bgr, f"{yv}", px1 - 10, gy - 10, font_size=14, color_bgr=(150, 172, 200),
                  anchor='topright')

    n = len(x_labels)
    for i, xl in enumerate(x_labels):
        xx = int(px1 + (i / max(1, n - 1)) * pw)
        draw_text(dst_bgr, xl, xx, py2 + 12, font_size=16, color_bgr=(190, 208, 230),
                  bold=True, anchor='midtop')

    reveal_pos = p * (n - 1)
    plot_roi = dst_bgr[py1:py2 + 1, px1:px2 + 1]
    for s in series_list:
        col = hex_bgr(s['color'])
        pts = []
        for i, v in enumerate(s['values']):
            xx = int(px1 + (i / max(1, n - 1)) * pw)
            yy = int(py2 - ((v - vmin) / span) * ph)
            pts.append((xx, yy))

        draw_pts = []
        for i in range(n):
            if i <= reveal_pos:
                draw_pts.append(pts[i])
            elif i - 1 < reveal_pos:
                frac = reveal_pos - (i - 1)
                ix = int(pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * frac)
                iy = int(pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * frac)
                draw_pts.append((ix, iy))
                break

        if len(draw_pts) >= 2:
            # Localized area fill blend on plot ROI only
            ov = plot_roi.copy()
            local_poly = [(pt[0] - px1, pt[1] - py1) for pt in draw_pts] + [
                (draw_pts[-1][0] - px1, py2 - py1),
                (draw_pts[0][0] - px1, py2 - py1),
            ]
            fill_poly_aa(ov, local_poly, col)
            cv2.addWeighted(ov, 0.14, plot_roi, 0.86, 0, plot_roi)

            cv2.polylines(dst_bgr, [np.array(draw_pts, dtype=np.int32)], False, col, 4, cv2.LINE_AA)
            for dp in draw_pts[:-1]:
                cv2.circle(dst_bgr, dp, 5, col, -1, cv2.LINE_AA)
            end_pt = draw_pts[-1]
            cv2.circle(dst_bgr, end_pt, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(dst_bgr, end_pt, 5, col, -1, cv2.LINE_AA)
            if p > 0.92:
                draw_text(dst_bgr, f"{s['values'][-1]}{unit}", end_pt[0] + 10, end_pt[1] - 12,
                          font_size=16, color_bgr=col, bold=True)


def draw_donut_chart(dst_bgr: np.ndarray, cx: int, cy: int, radius: int,
                     segments, center_big: str = '', center_sub: str = '',
                     progress: float = 1.0, dark_mode: bool = True):
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    total = sum(s[1] for s in segments)
    thickness = max(24, int(radius * 0.34))
    bg_ring = hex_bgr('#1E3252') if dark_mode else hex_bgr('#E2E8F0')
    cv2.circle(dst_bgr, (cx, cy), radius, bg_ring, thickness, cv2.LINE_AA)

    ang_cur = -90.0
    sweep_total = 360.0 * p
    drawn = 0.0
    for _, val, col_hex in segments:
        seg_deg = (val / max(1e-3, total)) * 360.0
        avail = clamp(sweep_total - drawn, 0.0, seg_deg)
        if avail > 3.5:
            cv2.ellipse(dst_bgr, (cx, cy), (radius, radius), 0,
                        ang_cur + 1.5, ang_cur + avail - 1.5,
                        hex_bgr(col_hex), thickness, cv2.LINE_AA)
        ang_cur += seg_deg
        drawn += seg_deg

    if center_big:
        txt_col = (255, 255, 255) if dark_mode else hex_bgr('#0F172A')
        sub_col = (180, 200, 224) if dark_mode else hex_bgr('#475569')
        draw_text(dst_bgr, center_big, cx, cy - 12, font_size=40, color_bgr=txt_col, bold=True, anchor='center', alpha=p)
        if center_sub:
            draw_text(dst_bgr, center_sub, cx, cy + 26, font_size=17, color_bgr=sub_col, bold=True, anchor='center', alpha=p)


def draw_timeline(dst_bgr: np.ndarray, x: int, y: int, w: int, milestones,
                  progress: float = 1.0, accent: str = '#FBBF24'):
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    ac_bgr = hex_bgr(accent)
    cv2.line(dst_bgr, (x, y), (x + w, y), hex_bgr('#294063'), 6, cv2.LINE_AA)
    prog_w = int(w * p)
    if prog_w > 2:
        cv2.line(dst_bgr, (x, y), (x + prog_w, y), ac_bgr, 6, cv2.LINE_AA)

    n = len(milestones)
    for i, (yr, desc) in enumerate(milestones):
        frac = i / max(1, n - 1)
        mx = int(x + frac * w)
        active = p >= frac - 0.04
        node_p = clamp((p - frac + 0.08) / 0.14, 0.0, 1.0)
        if active:
            cv2.circle(dst_bgr, (mx, y), int(16 * ease_out_back(node_p)), ac_bgr, -1, cv2.LINE_AA)
            cv2.circle(dst_bgr, (mx, y), 7, (15, 23, 42), -1, cv2.LINE_AA)
        else:
            cv2.circle(dst_bgr, (mx, y), 10, hex_bgr('#334155'), -1, cv2.LINE_AA)

        above = (i % 2 == 0)
        dy_yr = y - 54 if above else y + 26
        dy_ds = y - 92 if above else y + 60
        draw_text(dst_bgr, yr, mx, dy_yr, font_size=22,
                  color_bgr=ac_bgr if active else (140, 158, 180),
                  bold=True, anchor='midtop', alpha=0.35 + 0.65 * node_p)
        draw_text(dst_bgr, desc, mx, dy_ds, font_size=16, color_bgr=(235, 242, 250),
                  bold=False, max_width=190, align='center', anchor='midtop', alpha=0.25 + 0.75 * node_p)


def draw_vs_cards(dst_bgr: np.ndarray, x: int, y: int, w: int, h: int,
                  left_title: str, left_items, left_accent: str,
                  right_title: str, right_items, right_accent: str,
                  progress: float = 1.0):
    """Side-by-side comparison cards with glowing center VS badge."""
    p = ease_out_cubic(clamp(progress, 0.0, 1.0))
    if p <= 0.02:
        return
    gap = 46
    cw = (w - gap) // 2
    for side_idx, (cx, title, items, acc) in enumerate([
        (x, left_title, left_items, left_accent),
        (x + cw + gap, right_title, right_items, right_accent),
    ]):
        slide_dx = int((1.0 - p) * (-40 if side_idx == 0 else 40))
        card = np.zeros((h, cw, 4), dtype=np.uint8)
        fill_rounded_rect(card, 0, 0, cw, h, 18, (*hex_bgr('#132238'), 242))
        stroke_rounded_rect(card, 0, 0, cw, h, 18, (*hex_bgr(acc), 210), 2)
        fill_rounded_rect(card, 20, 0, cw - 40, 6, 3, hex_bgra(acc))
        overlay_bgra(dst_bgr, card, cx + slide_dx, y, alpha_mul=p)
        draw_text(dst_bgr, title, cx + slide_dx + cw // 2, y + 36, font_size=24,
                  color_bgr=hex_bgr(acc), bold=True, anchor='center', alpha=p)
        for j, it in enumerate(items):
            iy = y + 86 + j * 54
            cv2.circle(dst_bgr, (cx + slide_dx + 32, iy + 12), 6, hex_bgr(acc), -1, cv2.LINE_AA)
            draw_text(dst_bgr, it, cx + slide_dx + 50, iy, font_size=19,
                      color_bgr=(235, 242, 250), bold=False, max_width=cw - 72, alpha=p)

    vx, vy = x + w // 2, y + h // 2
    r = int(28 * ease_out_back(p))
    if r > 4:
        cv2.circle(dst_bgr, (vx, vy), r + 4, hex_bgr('#0B1426'), -1, cv2.LINE_AA)
        cv2.circle(dst_bgr, (vx, vy), r, hex_bgr('#FBBF24'), -1, cv2.LINE_AA)
        draw_text(dst_bgr, "VS", vx, vy, font_size=20, color_bgr=(15, 23, 42), bold=True, anchor='center', alpha=p)


# ---------------------------------------------------------------------------
# Smooth Scene Transitions
# ---------------------------------------------------------------------------
_DIAG_CACHE = {}


def apply_transition(prev_bgr: np.ndarray, next_bgr: np.ndarray, t: float, mode: str = 'crossfade') -> np.ndarray:
    p = ease_in_out_cubic(clamp(t, 0.0, 1.0))
    h, w = next_bgr.shape[:2]
    if mode == 'slide_left':
        out = np.empty_like(next_bgr)
        nx = int(round(w * p))
        if nx < w:
            out[:, :w - nx] = prev_bgr[:, nx:]
        if nx > 0:
            out[:, w - nx:] = next_bgr[:, :nx]
        return out
    elif mode == 'iris':
        max_r = int(math.hypot(w * 0.5, h * 0.5)) + 8
        r = int(max_r * p)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w // 2, h // 2), r, 255, -1, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (15, 15), 4)[:, :, None].astype(np.float32) / 255.0
        return (next_bgr.astype(np.float32) * mask + prev_bgr.astype(np.float32) * (1.0 - mask)).astype(np.uint8)
    elif mode == 'wipe_diagonal':
        if (h, w) not in _DIAG_CACHE:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            _DIAG_CACHE[(h, w)] = (xx / w) * 0.7 + (yy / h) * 0.3
        metric = _DIAG_CACHE[(h, w)]
        edge = p * 1.12 - 0.06
        alpha = np.clip((edge - metric) / 0.08 + 0.5, 0.0, 1.0)[:, :, None]
        return (next_bgr.astype(np.float32) * alpha + prev_bgr.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    else:
        return cv2.addWeighted(next_bgr, p, prev_bgr, 1.0 - p, 0)

