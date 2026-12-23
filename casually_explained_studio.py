import os
import math
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# =============================================================================
# 1. CASUALLY EXPLAINED STYLE CONSTANTS & COLOR PALETTE (MS PAINT AUTHENTIC)
# =============================================================================
class CEStyle:
    BG_WHITE = (255, 255, 255)          # Pure MS Paint white
    INK_BLACK = (0, 0, 0)               # Pure MS Paint black
    SKIN_BEIGE = (192, 220, 243)        # BGR for RGB(243, 220, 192) - Jamie signature beige
    SKIN_WHITE = (255, 255, 255)        # Standard NPC stickman head
    SKIN_TAN = (168, 202, 230)

    # Classic MS Paint flat bucket-fill palette (BGR)
    RED = (36, 28, 237)
    BLUE = (204, 72, 63)
    SKY_BLUE = (232, 162, 0)
    TEAR_BLUE = (255, 165, 65)
    LIGHT_BLUE = (245, 225, 190)
    GREEN = (76, 177, 34)
    LIME = (29, 230, 181)
    YELLOW = (0, 242, 255)
    GOLD = (35, 195, 245)
    ORANGE = (39, 127, 255)
    PURPLE = (164, 73, 163)
    GRAY_LIGHT = (235, 235, 235)
    GRAY_MID = (160, 160, 160)
    GRAY_DARK = (85, 85, 85)
    BROWN = (45, 85, 145)
    BLONDE = (110, 220, 250)
    PINK = (185, 165, 250)


# =============================================================================
# 2. GOOGLE FONT DOWNLOADER & CACHED OPENCV TTF TEXT RENDERER
# =============================================================================
class GoogleFontManager:
    """
    Downloads Comic Relief (exact metric match to Comic Sans MS on Google Fonts),
    Comic Neue, and Arimo directly from github.com/google/fonts.
    """
    GOOGLE_FONT_URLS = {
        "ComicRelief-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/comicrelief/ComicRelief-Regular.ttf",
        "ComicRelief-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/comicrelief/ComicRelief-Bold.ttf",
        "ComicNeue-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-Regular.ttf",
        "ComicNeue-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-Bold.ttf",
        "Arimo-Regular.ttf": "https://github.com/google/fonts/raw/main/apache/arimo/static/Arimo-Regular.ttf",
        "Arimo-Bold.ttf": "https://github.com/google/fonts/raw/main/apache/arimo/static/Arimo-Bold.ttf",
    }

    FALLBACK_SYSTEM_FONTS = [
        "C:/Windows/Fonts/comic.ttf",
        "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
        "/Library/Fonts/Comic Sans MS.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    def __init__(self, font_dir: str = "./assets/fonts"):
        self.font_dir = font_dir
        os.makedirs(self.font_dir, exist_ok=True)
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.downloaded_fonts: Dict[str, str] = {}
        self.using_fallback = False

    def download_all(self, timeout: int = 8) -> Dict[str, str]:
        for fname, url in self.GOOGLE_FONT_URLS.items():
            dest = os.path.join(self.font_dir, fname)
            if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
                self.downloaded_fonts[fname] = dest
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                if len(data) > 10_000 and data[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"true"):
                    with open(dest, "wb") as f:
                        f.write(data)
                    self.downloaded_fonts[fname] = dest
            except Exception as e:
                print(f"[GoogleFontManager] Offline/skip download ({e})")
                break
        return self.downloaded_fonts

    def resolve_font_path(self, preferred: str = "ComicRelief-Regular.ttf", bold: bool = False) -> Optional[str]:
        if bold and "Regular" in preferred:
            preferred = preferred.replace("Regular", "Bold")
        cand = os.path.join(self.font_dir, preferred)
        if os.path.exists(cand) and os.path.getsize(cand) > 10_000:
            self.using_fallback = False
            return cand
        alt = "ComicNeue-Bold.ttf" if bold else "ComicNeue-Regular.ttf"
        alt_path = os.path.join(self.font_dir, alt)
        if os.path.exists(alt_path) and os.path.getsize(alt_path) > 10_000:
            self.using_fallback = False
            return alt_path
        self.using_fallback = True
        for p in self.FALLBACK_SYSTEM_FONTS:
            if bold and "Regular" in p:
                bp = p.replace("Regular", "Bold")
                if os.path.exists(bp):
                    return bp
            if bold and p.endswith("comic.ttf"):
                bp = p.replace("comic.ttf", "comicbd.ttf")
                if os.path.exists(bp):
                    return bp
            if os.path.exists(p):
                return p
        return None

    def get_font(self, size: int = 36, bold: bool = False, family: str = "ComicRelief") -> ImageFont.FreeTypeFont:
        fname = f"{family}-{'Bold' if bold else 'Regular'}.ttf"
        key = (fname, size)
        if key not in self._cache:
            path = self.resolve_font_path(fname, bold=bold)
            self._cache[key] = ImageFont.truetype(path, size=size) if path else ImageFont.load_default()
        return self._cache[key]


class PaintTextRenderer:
    def __init__(self, font_mgr: GoogleFontManager):
        self.font_mgr = font_mgr
        self._measure_cache: Dict[tuple, Tuple[List[str], int, int]] = {}
        self._patch_cache: Dict[tuple, Tuple[np.ndarray, np.ndarray, int, int]] = {}

    def measure_multiline(self, text: str, size: int = 36, bold: bool = False,
                          max_width: Optional[int] = None, line_spacing: float = 1.25,
                          family: str = "ComicRelief") -> Tuple[List[str], int, int]:
        key = (text, size, bold, max_width, line_spacing, family)
        if key in self._measure_cache:
            return self._measure_cache[key]
        font = self.font_mgr.get_font(size=size, bold=bold, family=family)
        lines: List[str] = []
        dummy = Image.new("L", (10, 10))
        draw = ImageDraw.Draw(dummy)
        for para in text.split("\n"):
            if not max_width:
                lines.append(para)
                continue
            words = para.split(" ")
            cur = ""
            for w in words:
                test = (cur + " " + w).strip() if cur else w
                bb = draw.textbbox((0, 0), test, font=font)
                if bb[2] - bb[0] <= max_width or not cur:
                    cur = test
                else:
                    lines.append(cur)
                    cur = w
            if cur or not para:
                lines.append(cur)
        max_w = 0
        line_h = int(size * line_spacing)
        for ln in lines:
            bb = draw.textbbox((0, 0), ln if ln else " ", font=font)
            max_w = max(max_w, bb[2] - bb[0])
        total_h = max(line_h, len(lines) * line_h)
        res = (lines, max_w, total_h)
        self._measure_cache[key] = res
        return res

    def _render_patch(self, text: str, size: int, color: Tuple[int, int, int],
                      bold: bool, align: str, max_width: Optional[int],
                      line_spacing: float, family: str) -> Tuple[np.ndarray, np.ndarray, int, int]:
        key = (text, size, color, bold, align, max_width, line_spacing, family)
        if key in self._patch_cache:
            return self._patch_cache[key]
        lines, w, h = self.measure_multiline(text, size=size, bold=bold, max_width=max_width,
                                             line_spacing=line_spacing, family=family)
        pw, ph = max(4, w + 14), max(4, h + 16)
        mask_img = Image.new("L", (pw, ph), 0)
        draw = ImageDraw.Draw(mask_img)
        font = self.font_mgr.get_font(size=size, bold=bold, family=family)
        line_h = int(size * line_spacing)
        for i, ln in enumerate(lines):
            bb = draw.textbbox((0, 0), ln if ln else " ", font=font)
            lw = bb[2] - bb[0]
            if align == "center":
                lx = 4 + (w - lw) // 2
            elif align == "right":
                lx = 4 + (w - lw)
            else:
                lx = 4
            ly = 4 + i * line_h
            draw.text((lx, ly), ln, font=font, fill=255)
        alpha = np.asarray(mask_img, dtype=np.float32) / 255.0
        col_patch = np.empty((ph, pw, 3), dtype=np.float32)
        col_patch[:] = color
        res = (col_patch, alpha[:, :, None], w, h)
        self._patch_cache[key] = res
        return res

    def draw_text(self, img: np.ndarray, text: str, pos: Tuple[int, int],
                  size: int = 36, color: Tuple[int, int, int] = CEStyle.INK_BLACK,
                  bold: bool = False, align: str = "center", anchor: str = "center",
                  max_width: Optional[int] = None, bg_fill: Optional[Tuple[int, int, int]] = None,
                  border_color: Optional[Tuple[int, int, int]] = None, padding: int = 10,
                  line_spacing: float = 1.22, family: str = "ComicRelief",
                  underline: bool = False, strikethrough: bool = False) -> Tuple[int, int, int, int]:
        col_patch, alpha, w, h = self._render_patch(text, size, color, bold, align, max_width, line_spacing, family)
        x, y = int(pos[0]), int(pos[1])
        if anchor == "center":
            bx0, by0 = x - w // 2, y - h // 2
        elif anchor == "top_left":
            bx0, by0 = x, y
        elif anchor == "top_center":
            bx0, by0 = x - w // 2, y
        elif anchor == "bottom_center":
            bx0, by0 = x - w // 2, y - h
        else:
            bx0, by0 = x, y

        if bg_fill is not None:
            cv2.rectangle(img, (bx0 - padding, by0 - padding),
                          (bx0 + w + padding, by0 + h + padding), bg_fill, -1)
        if border_color is not None:
            cv2.rectangle(img, (bx0 - padding, by0 - padding),
                          (bx0 + w + padding, by0 + h + padding), border_color, 3)

        H, W = img.shape[:2]
        ph, pw = col_patch.shape[:2]
        tx0, ty0 = bx0 - 4, by0 - 4
        sx0, sy0 = max(0, tx0), max(0, ty0)
        sx1, sy1 = min(W, tx0 + pw), min(H, ty0 + ph)
        if sx1 > sx0 and sy1 > sy0:
            px0, py0 = sx0 - tx0, sy0 - ty0
            px1, py1 = px0 + (sx1 - sx0), py0 + (sy1 - sy0)
            a_crop = alpha[py0:py1, px0:px1]
            c_crop = col_patch[py0:py1, px0:px1]
            roi = img[sy0:sy1, sx0:sx1].astype(np.float32)
            img[sy0:sy1, sx0:sx1] = np.clip(roi * (1.0 - a_crop) + c_crop * a_crop, 0, 255).astype(np.uint8)

        if underline:
            cv2.line(img, (bx0, by0 + h + 2), (bx0 + w, by0 + h + 2), color, max(2, size // 12))
        if strikethrough:
            cv2.line(img, (bx0 - 4, by0 + h // 2), (bx0 + w + 4, by0 + h // 2), CEStyle.RED, max(3, size // 10))
        return (bx0 - padding, by0 - padding, bx0 + w + padding, by0 + h + padding)


# =============================================================================
# 3. MS PAINT ORGANIC STROKE ENGINE & GAG PRIMITIVES
# =============================================================================
class PaintPrimitives:
    @staticmethod
    def catmull_rom(pts, n_per_seg: int = 10) -> np.ndarray:
        pts = np.array(pts, dtype=np.float32)
        if len(pts) < 2:
            return pts
        if len(pts) == 2:
            ts = np.linspace(0, 1, n_per_seg)[:, None]
            return pts[0] * (1.0 - ts) + pts[1] * ts
        ext = np.vstack([pts[0] - (pts[1] - pts[0]), pts, pts[-1] + (pts[-1] - pts[-2])])
        out = []
        for i in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            for t in np.linspace(0, 1, n_per_seg, endpoint=False):
                t2, t3 = t * t, t * t * t
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
        out.append(pts[-1])
        return np.array(out, dtype=np.float32)

    @staticmethod
    def paint_stroke(img: np.ndarray, pts, color=CEStyle.INK_BLACK, thickness: int = 3,
                     closed: bool = False, seed: int = 0, amp: float = 0.85, smooth: bool = True):
        arr = PaintPrimitives.catmull_rom(pts, 10) if (smooth and len(pts) >= 3) else np.array(pts, dtype=np.float32)
        if len(arr) >= 2 and not smooth:
            dense = []
            n_seg = len(arr) if closed else len(arr) - 1
            for i in range(n_seg):
                p0, p1 = arr[i], arr[(i + 1) % len(arr)]
                steps = max(2, int(np.linalg.norm(p1 - p0) / 12))
                for k in range(steps):
                    t = k / steps
                    dense.append(p0 * (1.0 - t) + p1 * t)
            if not closed:
                dense.append(arr[-1])
            arr = np.array(dense, dtype=np.float32)
        if amp > 0 and len(arr) > 2:
            rng = np.random.default_rng(seed)
            t = np.linspace(0, 1, len(arr))
            wx = amp * (np.sin(t * rng.uniform(5, 10) + rng.uniform(0, 6)) + 0.3 * rng.normal(0, 0.3, len(arr)))
            wy = amp * (np.cos(t * rng.uniform(5, 10) + rng.uniform(0, 6)) + 0.3 * rng.normal(0, 0.3, len(arr)))
            arr[:, 0] += wx
            arr[:, 1] += wy
        jpts = np.round(arr).astype(np.int32)
        cv2.polylines(img, [jpts.reshape(-1, 1, 2)], closed, color, max(1, int(thickness)), lineType=cv2.LINE_8)
        return jpts

    @staticmethod
    def wobbly_polyline(img: np.ndarray, pts, color=CEStyle.INK_BLACK, thickness: int = 4,
                        closed: bool = False, seed: int = 0, amp: float = 0.8):
        return PaintPrimitives.paint_stroke(img, pts, color=color, thickness=thickness, closed=closed, seed=seed, amp=amp, smooth=False)

    @staticmethod
    def wobbly_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                    fill=None, outline=CEStyle.INK_BLACK, thickness: int = 4, seed: int = 1, amp: float = 1.0):
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if fill is not None:
            cv2.fillPoly(img, [np.array(corners, dtype=np.int32)], fill)
        if outline is not None:
            PaintPrimitives.wobbly_polyline(img, corners, color=outline, thickness=thickness, closed=True, seed=seed, amp=amp)

    @staticmethod
    def arrow(img: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int],
              color=CEStyle.RED, thickness: int = 4, head_len: int = 18, seed: int = 5, double_head: bool = False):
        PaintPrimitives.wobbly_polyline(img, [p0, p1], color=color, thickness=thickness, seed=seed, amp=0.9)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ang = math.atan2(dy, dx)
        for da in (2.55, -2.55):
            hx = int(p1[0] + head_len * math.cos(ang + da))
            hy = int(p1[1] + head_len * math.sin(ang + da))
            cv2.line(img, (int(p1[0]), int(p1[1])), (hx, hy), color, thickness, cv2.LINE_8)
        if double_head:
            ang2 = ang + math.pi
            for da in (2.55, -2.55):
                hx = int(p0[0] + head_len * math.cos(ang2 + da))
                hy = int(p0[1] + head_len * math.sin(ang2 + da))
                cv2.line(img, (int(p0[0]), int(p0[1])), (hx, hy), color, thickness, cv2.LINE_8)

    @staticmethod
    def red_circle_highlight(img: np.ndarray, cx: int, cy: int, rx: int, ry: int,
                             progress: float = 1.0, thickness: int = 5, seed: int = 7):
        n_total = 40
        n_draw = max(2, int(n_total * min(1.0, max(0.0, progress))))
        pts = []
        rng = np.random.default_rng(seed)
        for i in range(n_draw):
            a = -0.3 + (i / n_total) * 2.15 * math.pi
            r_scale = 1.0 + 0.04 * math.sin(3 * a) + rng.normal(0, 0.015)
            pts.append([cx + rx * r_scale * math.cos(a), cy + ry * r_scale * math.sin(a)])
        jpts = np.round(pts).astype(np.int32)
        cv2.polylines(img, [jpts.reshape(-1, 1, 2)], False, CEStyle.RED, thickness, cv2.LINE_8)

    @staticmethod
    def speech_bubble(img: np.ndarray, txt_renderer: PaintTextRenderer, text: str,
                      box_center: Tuple[int, int], tail_target: Tuple[int, int],
                      size: int = 28, max_width: int = 340, style: str = "speech", seed: int = 12):
        lines, w, h = txt_renderer.measure_multiline(text, size=size, max_width=max_width)
        pad_x, pad_y = 22, 16
        bw = max(120, w + pad_x * 2)
        bh = max(60, h + pad_y * 2)
        cx, cy = box_center
        x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2

        if style == "thought":
            pts = []
            for a in np.linspace(0, 2*math.pi, 32, endpoint=False):
                puff = 1.0 + 0.08 * abs(math.sin(6 * a))
                pts.append([cx + (bw * 0.55) * puff * math.cos(a), cy + (bh * 0.58) * puff * math.sin(a)])
            arr = np.round(pts).astype(np.int32)
            cv2.fillPoly(img, [arr], CEStyle.BG_WHITE)
            cv2.polylines(img, [arr.reshape(-1, 1, 2)], True, CEStyle.INK_BLACK, 3, cv2.LINE_8)
            for t_frac, rad in [(0.35, 11), (0.62, 7), (0.82, 4)]:
                bx = int(cx * (1 - t_frac) + tail_target[0] * t_frac)
                by = int(y1 * (1 - t_frac) + tail_target[1] * t_frac)
                cv2.circle(img, (bx, by), rad, CEStyle.BG_WHITE, -1, cv2.LINE_8)
                cv2.circle(img, (bx, by), rad, CEStyle.INK_BLACK, 3, cv2.LINE_8)
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), CEStyle.BG_WHITE, -1)
            PaintPrimitives.wobbly_polyline(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                                            CEStyle.INK_BLACK, 3, closed=True, seed=seed, amp=0.7)
            tx, ty = tail_target
            anchor_x = int(np.clip(tx, x0 + 30, x1 - 30))
            anchor_y = y1 if ty > cy else y0
            tail = np.array([[anchor_x - 12, anchor_y], [tx, ty], [anchor_x + 12, anchor_y]], dtype=np.int32)
            cv2.fillPoly(img, [tail], CEStyle.BG_WHITE)
            cv2.line(img, (anchor_x - 12, anchor_y), (tx, ty), CEStyle.INK_BLACK, 3, cv2.LINE_8)
            cv2.line(img, (tx, ty), (anchor_x + 12, anchor_y), CEStyle.INK_BLACK, 3, cv2.LINE_8)
            cv2.line(img, (anchor_x - 10, anchor_y), (anchor_x + 10, anchor_y), CEStyle.BG_WHITE, 5)

        txt_renderer.draw_text(img, text, (cx, cy), size=size, max_width=max_width, anchor="center", align="center")

    @staticmethod
    def sweat_drop(img: np.ndarray, x: int, y: int, s: float = 1.0):
        pts = np.array([
            [x, y - 14*s], [x + 8*s, y + 2*s], [x + 6*s, y + 10*s],
            [x, y + 13*s], [x - 6*s, y + 10*s], [x - 8*s, y + 2*s],
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], CEStyle.SKY_BLUE)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, CEStyle.INK_BLACK, max(2, int(2*s)), cv2.LINE_8)

    @staticmethod
    def lightbulb(img: np.ndarray, cx: int, cy: int, s: float = 1.0, lit: bool = True):
        col = CEStyle.YELLOW if lit else CEStyle.GRAY_LIGHT
        cv2.circle(img, (cx, cy), int(18*s), col, -1)
        cv2.circle(img, (cx, cy), int(18*s), CEStyle.INK_BLACK, max(2, int(2.5*s)))
        cv2.rectangle(img, (cx - int(8*s), cy + int(16*s)), (cx + int(8*s), cy + int(28*s)), CEStyle.GRAY_MID, -1)
        cv2.rectangle(img, (cx - int(8*s), cy + int(16*s)), (cx + int(8*s), cy + int(28*s)), CEStyle.INK_BLACK, max(2, int(2*s)))
        if lit:
            for a in np.linspace(-math.pi*0.85, -math.pi*0.15, 5):
                p0 = (int(cx + 24*s*math.cos(a)), int(cy + 24*s*math.sin(a)))
                p1 = (int(cx + 34*s*math.cos(a)), int(cy + 34*s*math.sin(a)))
                cv2.line(img, p0, p1, CEStyle.ORANGE, max(2, int(2.5*s)), cv2.LINE_8)

    @staticmethod
    def shock_burst(img: np.ndarray, cx: int, cy: int, s: float = 1.0):
        for a in (-2.4, -2.0, -1.57, -1.1, -0.7):
            p0 = (int(cx + 55*s*math.cos(a)), int(cy + 55*s*math.sin(a)))
            p1 = (int(cx + 76*s*math.cos(a)), int(cy + 76*s*math.sin(a)))
            cv2.line(img, p0, p1, CEStyle.INK_BLACK, max(2, int(3*s)), cv2.LINE_8)

    @staticmethod
    def censor_box(img: np.ndarray, cx: int, cy: int, w: int = 44, h: int = 24):
        cv2.rectangle(img, (cx - w//2, cy - h//2), (cx + w//2, cy + h//2), CEStyle.INK_BLACK, -1)

    @staticmethod
    def big_red_x(img: np.ndarray, cx: int, cy: int, size: int = 110, thickness: int = 12):
        PaintPrimitives.wobbly_polyline(img, [(cx - size, cy - size), (cx + size, cy + size)], CEStyle.RED, thickness, seed=81, amp=1.8)
        PaintPrimitives.wobbly_polyline(img, [(cx + size, cy - size), (cx - size, cy + size)], CEStyle.RED, thickness, seed=82, amp=1.8)


# =============================================================================
# 4. FUNNY CASUALLY EXPLAINED CHARACTER RIG & ANIMATION KIT
# =============================================================================
@dataclass
class CharacterSpec:
    skin: Tuple[int, int, int] = CEStyle.SKIN_BEIGE
    hair_style: str = "fluffy_curly"   # fluffy_curly, tight_curly, chaotic_scribble, messy_short, long, bald
    hair_color: Tuple[int, int, int] = CEStyle.INK_BLACK
    accessory: Optional[str] = None    # None, glasses, sunglasses, dunce_cap, tie
    seed: int = 42


class CharacterAnimator:
    @staticmethod
    def lip_sync(frame_idx: int, speed: int = 4, active: bool = True) -> bool:
        return active and ((frame_idx // max(1, speed)) % 2 == 0)

    @staticmethod
    def auto_blink(frame_idx: int, period: int = 72, dur: int = 3) -> bool:
        return (frame_idx % period) >= (period - dur)

    @staticmethod
    def walk_pose(frame_idx: int, speed: int = 6) -> str:
        return "walk_1" if ((frame_idx // max(1, speed)) % 2 == 0) else "walk_2"

    @staticmethod
    def boil_seed(frame_idx: int, boil_fps: int = 4, video_fps: int = 24) -> int:
        step = max(1, video_fps // max(1, boil_fps))
        return (frame_idx // step) % 3

    @staticmethod
    def ease_out(t: float) -> float:
        t = max(0.0, min(1.0, t))
        return 1.0 - (1.0 - t) ** 3


class StickCharacterRig:
    @staticmethod
    def narrator_preset() -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_BEIGE, hair_style="fluffy_curly", hair_color=CEStyle.INK_BLACK, seed=42)

    @staticmethod
    def npc_prof_preset() -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="bald", accessory="glasses", seed=101)

    @staticmethod
    def npc_bro_preset() -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="messy_short", hair_color=CEStyle.BROWN, accessory="sunglasses", seed=202)

    @staticmethod
    def npc_suit_preset() -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="messy_short", hair_color=CEStyle.INK_BLACK, accessory="tie", seed=404)

    @staticmethod
    def npc_female_preset(seed: int = 505) -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="long", hair_color=CEStyle.BROWN, seed=seed)

    @staticmethod
    def npc_dunce_preset() -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="bald", accessory="dunce_cap", seed=606)

    @staticmethod
    def npc_plain_preset(seed: int = 303, hair_style: str = "messy_short", hair_color=CEStyle.INK_BLACK) -> CharacterSpec:
        return CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style=hair_style, hair_color=hair_color, seed=seed)

    @staticmethod
    def _draw_curly_hair(img, hx, hy, rx, ry, s, style, color, tilt, face_dir, seed):
        rng = np.random.default_rng(seed)
        def rot(px0, py0):
            return (hx + px0*math.cos(tilt) - py0*math.sin(tilt),
                    hy + px0*math.sin(tilt) + py0*math.cos(tilt))

        dx_h = -face_dir * 6 * s
        if style == "tight_curly":
            outer_r, top_lift, curl_r, forehead_y = 1.03, 2.0*s, (4.5, 6.8), -0.34
        elif style == "chaotic_scribble":
            outer_r, top_lift, curl_r, forehead_y = 1.07, 3.5*s, (5.5, 8.8), -0.30
        else:
            outer_r, top_lift, curl_r, forehead_y = 1.10, 4.5*s, (5.8, 9.0), -0.36

        pts = []
        for a in np.linspace(-math.pi*0.92, -math.pi*0.08, 30):
            rb = outer_r + 0.055*abs(math.sin(a*12)) + rng.uniform(-0.01, 0.02)
            pts.append(rot(dx_h + rx*rb*math.cos(a), ry*rb*math.sin(a) - top_lift))

        x_r = dx_h + rx * outer_r * math.cos(-math.pi*0.08)
        y_r = ry * outer_r * math.sin(-math.pi*0.08) - top_lift
        x_l = dx_h + rx * outer_r * math.cos(-math.pi*0.92)
        y_l = ry * outer_r * math.sin(-math.pi*0.92) - top_lift
        for t in np.linspace(0.0, 1.0, 26):
            px0 = x_r * (1 - t) + x_l * t
            arch = -ry * 0.22 * math.sin(math.pi * t)
            bumps = 4.2 * s * math.sin(t * math.pi * 11 + 0.5)
            py0 = min(y_r * (1 - t) + y_l * t + arch + bumps, ry * forehead_y)
            pts.append(rot(px0, py0))

        cv2.fillPoly(img, [np.round(pts).astype(np.int32)], color)
        for a in np.linspace(-math.pi*0.90, -math.pi*0.10, 19):
            cx0, cy0 = rot(dx_h + rx*(outer_r - 0.03)*math.cos(a), ry*(outer_r - 0.03)*math.sin(a) - top_lift)
            cv2.circle(img, (int(cx0), int(cy0)), max(2, int(rng.uniform(*curl_r)*s)), color, -1, cv2.LINE_8)

    @classmethod
    def draw(cls, img: np.ndarray, cx: float, cy: float, scale: float = 1.0,
             spec: Optional[CharacterSpec] = None, expr: str = "smile", pose: str = "idle",
             gaze: Tuple[float, float] = (0.0, 0.0), talk_open: bool = False,
             blink: bool = False, prop: Optional[str] = None,
             head_tilt: float = 0.0, face_dir: float = 0.0, spine_lean: float = -4.0,
             tears: bool = False, frame_boil_seed: int = 0) -> Dict[str, Tuple[int, int]]:
        if spec is None:
            spec = cls.narrator_preset()
        s = scale
        t_head = max(2, int(round(4.0 * s)))
        t_limb = max(2, int(round(3.1 * s)))
        t_face = max(2, int(round(2.9 * s)))
        seed = spec.seed + frame_boil_seed
        rng = np.random.default_rng(seed)

        rx, ry = 49 * s, 50 * s
        torso_h = 82 * s
        leg_h = 86 * s
        hx, hy = cx, cy - (torso_h * 0.95 + ry)
        lean = spine_lean * s

        if pose == "slump":
            hx -= 11 * s; hy += 12 * s; lean -= 7 * s
        elif pose == "fall":
            hx -= 16 * s; hy += 12 * s; lean += 12 * s

        neck = (hx + 2 * s, hy + ry - 5 * s)
        sh_y = hy + ry + 11 * s
        sh = (cx + lean * 0.35, sh_y)
        mid_sp = (cx + lean * 0.95, sh_y + torso_h * 0.48)
        hip = (cx + lean * 0.45, sh_y + torso_h)

        if pose == "sit":
            l_leg = [hip, (hip[0]-28*s, hip[1]+6*s), (hip[0]-34*s, hip[1]+64*s)]
            r_leg = [hip, (hip[0]+28*s, hip[1]+6*s), (hip[0]+32*s, hip[1]+64*s)]
        elif pose == "walk_1":
            l_leg = [hip, (hip[0]-20*s, hip[1]+40*s), (hip[0]-38*s, hip[1]+82*s)]
            r_leg = [hip, (hip[0]+20*s, hip[1]+38*s), (hip[0]+34*s, hip[1]+84*s)]
        elif pose == "walk_2":
            l_leg = [hip, (hip[0]-10*s, hip[1]+42*s), (hip[0]-12*s, hip[1]+86*s)]
            r_leg = [hip, (hip[0]+14*s, hip[1]+40*s), (hip[0]+18*s, hip[1]+84*s)]
        elif pose == "fall":
            l_leg = [hip, (hip[0]-32*s, hip[1]+22*s), (hip[0]-58*s, hip[1]+50*s)]
            r_leg = [hip, (hip[0]+26*s, hip[1]+28*s), (hip[0]+52*s, hip[1]+56*s)]
        elif pose == "slump":
            l_leg = [hip, (hip[0]-10*s, hip[1]+leg_h*0.50), (hip[0]-14*s, hip[1]+leg_h)]
            r_leg = [hip, (hip[0]+12*s, hip[1]+leg_h*0.48), (hip[0]+16*s, hip[1]+leg_h)]
        else:
            l_leg = [hip, (hip[0]-13*s, hip[1]+leg_h*0.48), (hip[0]-19*s, hip[1]+leg_h)]
            r_leg = [hip, (hip[0]+14*s, hip[1]+leg_h*0.46), (hip[0]+18*s, hip[1]+leg_h)]

        PaintPrimitives.paint_stroke(img, l_leg, CEStyle.INK_BLACK, t_limb, seed=seed+1, amp=0.9*s, smooth=True)
        PaintPrimitives.paint_stroke(img, [l_leg[-1], (l_leg[-1][0]-14*s, l_leg[-1][1]+1*s)], CEStyle.INK_BLACK, t_limb, seed=seed+2, amp=0.4*s, smooth=False)
        PaintPrimitives.paint_stroke(img, r_leg, CEStyle.INK_BLACK, t_limb, seed=seed+3, amp=0.9*s, smooth=True)
        PaintPrimitives.paint_stroke(img, [r_leg[-1], (r_leg[-1][0]+15*s, r_leg[-1][1]-1*s)], CEStyle.INK_BLACK, t_limb, seed=seed+4, amp=0.4*s, smooth=False)

        PaintPrimitives.paint_stroke(img, [neck, sh, mid_sp, hip], CEStyle.INK_BLACK, t_limb, seed=seed+5, amp=0.9*s, smooth=True)

        if spec.accessory == "tie":
            tie_pts = np.array([[sh[0], sh[1]+2*s], [sh[0]-6*s, sh[1]+34*s], [sh[0], sh[1]+46*s], [sh[0]+6*s, sh[1]+34*s]], dtype=np.int32)
            cv2.fillPoly(img, [tie_pts], CEStyle.RED)
            cv2.polylines(img, [tie_pts.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2*s)), cv2.LINE_8)

        hand_tips = []
        if pose == "arms_wide":
            l_arm = [sh, (sh[0]-36*s, sh[1]+16*s), (sh[0]-66*s, sh[1]-10*s)]
            r_arm = [sh, (sh[0]+38*s, sh[1]+12*s), (sh[0]+70*s, sh[1]-16*s)]
            hand_tips = [(-1, l_arm[-1]), (1, r_arm[-1])]
        elif pose == "wtf":
            l_arm = [sh, (sh[0]-16*s, sh[1]+34*s), (sh[0]-13*s, sh[1]+68*s)]
            r_arm = [sh, (sh[0]+34*s, sh[1]+16*s), (sh[0]+64*s, sh[1]-10*s)]
            hand_tips = [(1, r_arm[-1])]
        elif pose == "shrug":
            l_arm = [sh, (sh[0]-30*s, sh[1]+26*s), (sh[0]-54*s, sh[1]+4*s)]
            r_arm = [sh, (sh[0]+34*s, sh[1]+18*s), (sh[0]+58*s, sh[1]-8*s)]
            hand_tips = [(-1, l_arm[-1]), (1, r_arm[-1])]
        elif pose == "point_right":
            l_arm = [sh, (sh[0]-18*s, sh[1]+34*s), (sh[0]-16*s, sh[1]+68*s)]
            r_arm = [sh, (sh[0]+38*s, sh[1]+6*s), (sh[0]+78*s, sh[1]-2*s)]
        elif pose == "point_left":
            l_arm = [sh, (sh[0]-38*s, sh[1]+6*s), (sh[0]-78*s, sh[1]-2*s)]
            r_arm = [sh, (sh[0]+18*s, sh[1]+34*s), (sh[0]+16*s, sh[1]+68*s)]
        elif pose == "point_up":
            l_arm = [sh, (sh[0]-18*s, sh[1]+32*s), (sh[0]-16*s, sh[1]+66*s)]
            r_arm = [sh, (sh[0]+34*s, sh[1]-8*s), (sh[0]+50*s, sh[1]-54*s)]
        elif pose == "hands_hips":
            l_arm = [sh, (sh[0]-34*s, sh[1]+26*s), (hip[0]-12*s, hip[1]-20*s)]
            r_arm = [sh, (sh[0]+34*s, sh[1]+26*s), (hip[0]+12*s, hip[1]-20*s)]
        elif pose == "think":
            l_arm = [sh, (sh[0]-20*s, sh[1]+32*s), (sh[0]-16*s, sh[1]+68*s)]
            r_arm = [sh, (sh[0]+32*s, sh[1]+18*s), (hx + 12*s, hy + ry - 2*s)]
        elif pose == "facepalm":
            l_arm = [sh, (sh[0]-20*s, sh[1]+34*s), (sh[0]-16*s, sh[1]+68*s)]
            r_arm = [sh, (sh[0]+36*s, sh[1]+10*s), (hx + 10*s, hy + 4*s)]
        elif pose == "celebrate":
            l_arm = [sh, (sh[0]-34*s, sh[1]-10*s), (sh[0]-50*s, sh[1]-52*s)]
            r_arm = [sh, (sh[0]+34*s, sh[1]-10*s), (sh[0]+50*s, sh[1]-52*s)]
            hand_tips = [(-1, l_arm[-1]), (1, r_arm[-1])]
        elif pose == "fall":
            l_arm = [sh, (sh[0]-36*s, sh[1]-14*s), (sh[0]-64*s, sh[1]-40*s)]
            r_arm = [sh, (sh[0]+36*s, sh[1]-14*s), (sh[0]+64*s, sh[1]-40*s)]
            hand_tips = [(-1, l_arm[-1]), (1, r_arm[-1])]
        elif pose == "hold_right":
            l_arm = [sh, (sh[0]-18*s, sh[1]+32*s), (sh[0]-16*s, sh[1]+66*s)]
            r_arm = [sh, (sh[0]+32*s, sh[1]+20*s), (sh[0]+56*s, sh[1]+4*s)]
        elif pose == "typing":
            l_arm = [sh, (sh[0]-14*s, sh[1]+24*s), (sh[0]+22*s, sh[1]+30*s)]
            r_arm = [sh, (sh[0]+18*s, sh[1]+22*s), (sh[0]+48*s, sh[1]+28*s)]
        elif pose == "slump":
            l_arm = [sh, (sh[0]-18*s, sh[1]+38*s), (sh[0]-16*s, sh[1]+72*s)]
            r_arm = [sh, (sh[0]+18*s, sh[1]+38*s), (sh[0]+16*s, sh[1]+72*s)]
        else:
            l_arm = [sh, (sh[0]-18*s, sh[1]+32*s), (sh[0]-20*s, sh[1]+66*s)]
            r_arm = [sh, (sh[0]+18*s, sh[1]+34*s), (sh[0]+22*s, sh[1]+68*s)]

        PaintPrimitives.paint_stroke(img, l_arm, CEStyle.INK_BLACK, t_limb, seed=seed+6, amp=0.9*s, smooth=True)
        PaintPrimitives.paint_stroke(img, r_arm, CEStyle.INK_BLACK, t_limb, seed=seed+7, amp=0.9*s, smooth=True)

        for dx, hp in hand_tips:
            cv2.line(img, (int(hp[0]), int(hp[1])), (int(hp[0] + dx*6*s), int(hp[1] - 8*s)), CEStyle.INK_BLACK, max(2, t_limb), cv2.LINE_8)
            cv2.line(img, (int(hp[0]), int(hp[1])), (int(hp[0] + dx*8*s), int(hp[1] - 2*s)), CEStyle.INK_BLACK, max(2, t_limb), cv2.LINE_8)

        rh = r_arm[-1]
        if prop == "pointer":
            PaintPrimitives.wobbly_polyline(img, [rh, (rh[0] + 62*s, rh[1] - 40*s)], CEStyle.BROWN, max(2, int(3.5*s)), seed=seed+8)
        elif prop == "mug":
            mx, my0 = int(rh[0]), int(rh[1] - 6*s)
            cv2.rectangle(img, (mx - int(11*s), my0 - int(14*s)), (mx + int(11*s), my0 + int(10*s)), CEStyle.BG_WHITE, -1)
            cv2.rectangle(img, (mx - int(11*s), my0 - int(14*s)), (mx + int(11*s), my0 + int(10*s)), CEStyle.INK_BLACK, max(2, int(2.5*s)))
            cv2.ellipse(img, (mx + int(12*s), my0 - int(2*s)), (int(6*s), int(7*s)), 0, -90, 90, CEStyle.INK_BLACK, max(2, int(2.2*s)))
        elif prop == "lemon":
            lx0, ly0 = int(rh[0] + 6*s), int(rh[1] - 6*s)
            cv2.ellipse(img, (lx0, ly0), (int(15*s), int(10*s)), -20, 0, 360, CEStyle.YELLOW, -1, cv2.LINE_8)
            cv2.ellipse(img, (lx0, ly0), (int(15*s), int(10*s)), -20, 0, 360, CEStyle.INK_BLACK, max(2, int(2.2*s)), cv2.LINE_8)
        elif prop == "clipboard":
            cx0, cy0 = int(rh[0] + 10*s), int(rh[1] - 4*s)
            PaintPrimitives.wobbly_rect(img, cx0-int(16*s), cy0-int(22*s), cx0+int(16*s), cy0+int(22*s),
                                        fill=CEStyle.BROWN, outline=CEStyle.INK_BLACK, thickness=max(2, int(2.5*s)), seed=seed+9)
            cv2.rectangle(img, (cx0-int(11*s), cy0-int(15*s)), (cx0+int(11*s), cy0+int(16*s)), CEStyle.BG_WHITE, -1)
        elif prop == "trophy":
            tx0, ty0 = int(rh[0] + 16*s), int(rh[1] - 12*s)
            cup = np.array([[tx0-14*s, ty0-14*s], [tx0+14*s, ty0-14*s], [tx0+9*s, ty0+4*s], [tx0-9*s, ty0+4*s]], dtype=np.int32)
            cv2.fillPoly(img, [cup], CEStyle.GOLD)
            cv2.polylines(img, [cup.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2.2*s)))
            cv2.rectangle(img, (tx0-int(8*s), ty0+int(4*s)), (tx0+int(8*s), ty0+int(14*s)), CEStyle.BROWN, -1)

        if spec.hair_style == "long":
            back_pts = np.array([
                [hx - rx*1.05, hy - ry*0.2], [hx - rx*1.25, hy + ry*1.25],
                [hx + rx*1.25, hy + ry*1.25], [hx + rx*1.05, hy - ry*0.2],
            ], dtype=np.int32)
            cv2.fillPoly(img, [back_pts], spec.hair_color)
            cv2.polylines(img, [back_pts.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(3*s)), cv2.LINE_8)

        head_pts = []
        for a in np.linspace(0, 2*math.pi, 40, endpoint=False):
            cheek = 1.0 + 0.055 * math.sin(a)
            wob = 1.0 + 0.022 * math.sin(2*a + 0.6) + 0.014 * math.cos(3*a) + rng.normal(0, 0.009)
            px0 = rx * cheek * wob * math.cos(a)
            py0 = ry * wob * math.sin(a)
            head_pts.append([hx + px0*math.cos(head_tilt) - py0*math.sin(head_tilt),
                             hy + px0*math.sin(head_tilt) + py0*math.cos(head_tilt)])
        head_arr = np.round(head_pts).astype(np.int32)
        cv2.fillPoly(img, [head_arr], spec.skin)
        cv2.polylines(img, [head_arr.reshape(-1,1,2)], True, CEStyle.INK_BLACK, t_head, lineType=cv2.LINE_8)

        if spec.hair_style in ("fluffy_curly", "tight_curly", "chaotic_scribble", "curly_black"):
            cls._draw_curly_hair(img, hx, hy, rx, ry, s, spec.hair_style, spec.hair_color, head_tilt, face_dir, seed+20)
        elif spec.hair_style == "messy_short":
            dx_h = -face_dir * 4 * s
            pts = np.array([
                [hx+dx_h - rx*0.92, hy - ry*0.32], [hx+dx_h - rx*0.82, hy - ry*0.94],
                [hx+dx_h - rx*0.20, hy - ry*1.12], [hx+dx_h + rx*0.35, hy - ry*1.08],
                [hx+dx_h + rx*0.90, hy - ry*0.80], [hx+dx_h + rx*0.95, hy - ry*0.30],
                [hx+dx_h + rx*0.42, hy - ry*0.56], [hx+dx_h - rx*0.10, hy - ry*0.44],
                [hx+dx_h - rx*0.52, hy - ry*0.58],
            ], dtype=np.int32)
            cv2.fillPoly(img, [pts], spec.hair_color)
            cv2.polylines(img, [pts.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2.8*s)), cv2.LINE_8)
        elif spec.hair_style == "long":
            bang = np.array([[hx - rx*0.95, hy - ry*0.3], [hx - rx*0.7, hy - ry*1.05],
                             [hx, hy - ry*1.1], [hx + rx*0.75, hy - ry*1.02],
                             [hx + rx*0.95, hy - ry*0.25], [hx, hy - ry*0.65]], dtype=np.int32)
            cv2.fillPoly(img, [bang], spec.hair_color)
            cv2.polylines(img, [bang.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2.8*s)), cv2.LINE_8)

        if spec.accessory == "dunce_cap":
            cap = np.array([[hx - 28*s, hy - ry*0.82], [hx, hy - ry*1.95], [hx + 28*s, hy - ry*0.82]], dtype=np.int32)
            cv2.fillPoly(img, [cap], CEStyle.BG_WHITE)
            cv2.polylines(img, [cap.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(3*s)), cv2.LINE_8)

        def rot_pt(px0, py0):
            return (hx + px0*math.cos(head_tilt) - py0*math.sin(head_tilt),
                    hy + px0*math.sin(head_tilt) + py0*math.cos(head_tilt))

        fx = face_dir * 10.5 * s
        ey_off = 1 * s
        p_rad = max(2, int(round((2.1 if expr in ("smile", "o_O", "shock", "stressed") else 2.5) * s)))

        if expr == "o_O":
            eyes = [(fx - 14*s, ey_off + 1*s, 10.5*s, 13.5*s, (0.25 + gaze[0], gaze[1])),
                    (fx + 14*s, ey_off - 2*s, 13.5*s, 17.5*s, (-0.10 + gaze[0], -0.05 + gaze[1]))]
        elif expr == "derp":
            eyes = [(fx - 13*s, ey_off, 12.0*s, 15.5*s, (-0.52, -0.15)),
                    (fx + 13*s, ey_off, 12.0*s, 15.5*s, (0.52, 0.15))]
        elif expr == "shock":
            eyes = [(fx - 14*s, ey_off, 13.0*s, 17.0*s, (0.0, 0.0)),
                    (fx + 14*s, ey_off, 13.5*s, 17.5*s, (0.0, 0.0))]
        elif expr == "stressed":
            eyes = [(fx - 13*s, ey_off - 2*s, 12.0*s, 15.5*s, (0.05, 0.05)),
                    (fx + 13*s, ey_off - 2*s, 12.5*s, 16.0*s, (-0.05, 0.05))]
        else:
            eyes = [(fx - 13*s, ey_off, 11.5*s, 15.5*s, (0.05 + gaze[0], gaze[1])),
                    (fx + 13*s, ey_off - 1*s, 12.5*s, 16.5*s, (-0.05 + gaze[0], 0.04 + gaze[1]))]

        if tears:
            for ex0, ey0, erx, ery, _ in eyes:
                tx0, ty0 = rot_pt(ex0, ey0 + ery*0.6)
                cv2.rectangle(img, (int(tx0-4*s), int(ty0)), (int(tx0+4*s), int(ty0+32*s)), CEStyle.TEAR_BLUE, -1)

        el_c = rot_pt(eyes[0][0], eyes[0][1])
        er_c = rot_pt(eyes[1][0], eyes[1][1])

        for idx_e, (ex0, ey0, erx, ery, (gx, gy)) in enumerate(eyes):
            ex, ey = rot_pt(ex0, ey0)
            if blink or expr == "blink" or (expr == "wink" and idx_e == 1):
                cv2.line(img, (int(ex-erx), int(ey)), (int(ex+erx), int(ey)), CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)
            elif expr == "dead":
                cv2.line(img, (int(ex-8*s), int(ey-8*s)), (int(ex+8*s), int(ey+8*s)), CEStyle.INK_BLACK, max(2, t_face))
                cv2.line(img, (int(ex+8*s), int(ey-8*s)), (int(ex-8*s), int(ey+8*s)), CEStyle.INK_BLACK, max(2, t_face))
            else:
                ep = []
                for a in np.linspace(0, 2*math.pi, 24, endpoint=False):
                    w = 1.0 + rng.normal(0, 0.025)
                    ep.append([ex + erx*w*math.cos(a), ey + ery*w*math.sin(a)])
                earr = np.round(ep).astype(np.int32)
                cv2.fillPoly(img, [earr], CEStyle.BG_WHITE)
                cv2.polylines(img, [earr.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)
                if expr == "smug":
                    lid_y = int(ey - ery*0.18)
                    cv2.rectangle(img, (int(ex-erx-3), int(ey-ery-4)), (int(ex+erx+3), lid_y), spec.skin, -1)
                    cv2.line(img, (int(ex-erx-2), lid_y), (int(ex+erx+2), lid_y), CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)
                    cv2.circle(img, (int(ex + gx*erx*0.35), int(ey + ery*0.28)), p_rad, CEStyle.INK_BLACK, -1, cv2.LINE_8)
                else:
                    cv2.circle(img, (int(ex + np.clip(gx, -0.6, 0.6)*erx*0.45), int(ey + np.clip(gy, -0.6, 0.6)*ery*0.45)), p_rad, CEStyle.INK_BLACK, -1, cv2.LINE_8)
                if expr == "stressed":
                    eb = [rot_pt(ex0 - erx*0.65, ey0 + ery + 2.5*s), rot_pt(ex0, ey0 + ery + 5.0*s), rot_pt(ex0 + erx*0.65, ey0 + ery + 2.5*s)]
                    PaintPrimitives.paint_stroke(img, eb, CEStyle.INK_BLACK, max(1, t_face-1), seed=seed+60+idx_e, amp=0.15*s, smooth=True)

        if expr == "angry" and not blink:
            cv2.line(img, (int(el_c[0] - 10*s), int(el_c[1] - 20*s)), (int(el_c[0] + 10*s), int(el_c[1] - 13*s)), CEStyle.INK_BLACK, max(2, int(3.2*s)), cv2.LINE_8)
            cv2.line(img, (int(er_c[0] - 10*s), int(er_c[1] - 13*s)), (int(er_c[0] + 10*s), int(er_c[1] - 20*s)), CEStyle.INK_BLACK, max(2, int(3.2*s)), cv2.LINE_8)
        elif expr == "sad" and not blink:
            cv2.line(img, (int(el_c[0] - 10*s), int(el_c[1] - 13*s)), (int(el_c[0] + 8*s), int(el_c[1] - 20*s)), CEStyle.INK_BLACK, max(2, int(2.8*s)), cv2.LINE_8)
            cv2.line(img, (int(er_c[0] - 8*s), int(er_c[1] - 20*s)), (int(er_c[0] + 10*s), int(er_c[1] - 13*s)), CEStyle.INK_BLACK, max(2, int(2.8*s)), cv2.LINE_8)

        if spec.accessory == "glasses":
            for ec in (el_c, er_c):
                cv2.rectangle(img, (int(ec[0]-14*s), int(ec[1]-15*s)), (int(ec[0]+14*s), int(ec[1]+14*s)), CEStyle.INK_BLACK, max(2, int(2.4*s)), cv2.LINE_8)
            cv2.line(img, (int(el_c[0]+14*s), int(el_c[1]-3*s)), (int(er_c[0]-14*s), int(er_c[1]-3*s)), CEStyle.INK_BLACK, max(2, int(2.4*s)), cv2.LINE_8)
            cv2.line(img, (int(hx-rx+2*s), int(el_c[1]-5*s)), (int(el_c[0]-14*s), int(el_c[1]-4*s)), CEStyle.INK_BLACK, max(2, int(2.2*s)), cv2.LINE_8)
            cv2.line(img, (int(er_c[0]+14*s), int(er_c[1]-4*s)), (int(hx+rx-2*s), int(er_c[1]-5*s)), CEStyle.INK_BLACK, max(2, int(2.2*s)), cv2.LINE_8)
        elif spec.accessory == "sunglasses":
            for ec in (el_c, er_c):
                cv2.rectangle(img, (int(ec[0]-15*s), int(ec[1]-15*s)), (int(ec[0]+15*s), int(ec[1]+13*s)), (15,15,15), -1)
                cv2.line(img, (int(ec[0]-9*s), int(ec[1]-9*s)), (int(ec[0]-2*s), int(ec[1]-2*s)), (220,220,220), max(1, int(2*s)), cv2.LINE_8)
            cv2.line(img, (int(el_c[0]+15*s), int(el_c[1]-6*s)), (int(er_c[0]-15*s), int(er_c[1]-6*s)), (15,15,15), max(2, int(3*s)))
            cv2.line(img, (int(hx-rx+2*s), int(el_c[1]-7*s)), (int(el_c[0]-15*s), int(el_c[1]-6*s)), (15,15,15), max(2, int(2.5*s)))
            cv2.line(img, (int(er_c[0]+15*s), int(er_c[1]-6*s)), (int(hx+rx-2*s), int(er_c[1]-7*s)), (15,15,15), max(2, int(2.5*s)))

        my0 = 28 * s
        if talk_open:
            mx, my = rot_pt(fx, my0 + 1*s)
            cv2.ellipse(img, (int(mx), int(my)), (int(11*s), int(6.5*s)), math.degrees(head_tilt), 0, 360, (50, 50, 150), -1, cv2.LINE_8)
            cv2.ellipse(img, (int(mx), int(my)), (int(11*s), int(6.5*s)), math.degrees(head_tilt), 0, 360, CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)
        elif expr in ("smile", "idle", "wink", "derp"):
            mpts = [rot_pt(fx-17*s, my0-4*s), rot_pt(fx-4*s, my0+7*s), rot_pt(fx+9*s, my0+6*s), rot_pt(fx+18*s, my0-6*s)]
            PaintPrimitives.paint_stroke(img, mpts, CEStyle.INK_BLACK, max(2, t_face), seed=seed+30, amp=0.45*s, smooth=True)
        elif expr == "o_O":
            mpts = [rot_pt(fx-10*s, my0-1*s), rot_pt(fx, my0+5*s), rot_pt(fx+11*s, my0-3*s)]
            PaintPrimitives.paint_stroke(img, mpts, CEStyle.INK_BLACK, max(2, t_face), seed=seed+31, amp=0.4*s, smooth=True)
        elif expr == "smug":
            mpts = [rot_pt(fx-13*s, my0+3*s), rot_pt(fx+2*s, my0+2*s), rot_pt(fx+16*s, my0-5*s)]
            PaintPrimitives.paint_stroke(img, mpts, CEStyle.INK_BLACK, max(2, t_face), seed=seed+32, amp=0.35*s, smooth=True)
        elif expr in ("flat", "dead"):
            p0, p1 = rot_pt(fx-13*s, my0+1*s), rot_pt(fx+13*s, my0)
            cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)
        elif expr in ("sad", "angry"):
            mpts = [rot_pt(fx-13*s, my0+6*s), rot_pt(fx, my0-2*s), rot_pt(fx+13*s, my0+7*s)]
            PaintPrimitives.paint_stroke(img, mpts, CEStyle.INK_BLACK, max(2, t_face), seed=seed+34, amp=0.35*s, smooth=True)
        elif expr == "stressed":
            mpts = [rot_pt(fx-15*s, my0+5*s), rot_pt(fx-7*s, my0+1*s), rot_pt(fx, my0+6*s), rot_pt(fx+7*s, my0+1*s), rot_pt(fx+15*s, my0+5*s)]
            PaintPrimitives.paint_stroke(img, mpts, CEStyle.INK_BLACK, max(2, t_face), seed=seed+35, amp=0.25*s, smooth=True)
        elif expr == "shock":
            mx, my = rot_pt(fx+1*s, my0+2*s)
            cv2.ellipse(img, (int(mx), int(my)), (int(6.5*s), int(8.5*s)), 8, 0, 360, CEStyle.BG_WHITE, -1, cv2.LINE_8)
            cv2.ellipse(img, (int(mx), int(my)), (int(6.5*s), int(8.5*s)), 8, 0, 360, CEStyle.INK_BLACK, max(2, t_face), cv2.LINE_8)

        return {"head": (int(hx), int(hy)), "shoulder": (int(sh[0]), int(sh[1])), "hip": (int(hip[0]), int(hip[1]))}


# =============================================================================
# 5. EXPLAINER KIT: CHARTS, VENN, TIER LIST, DESK, DUCK CAMEO
# =============================================================================
class ExplainerKit:
    @staticmethod
    def duck_cameo(img: np.ndarray, x: int, y: int, s: float = 1.0, facing: int = 1, has_mug: bool = False):
        d = facing
        body = np.array([[x-22*d*s, y], [x-10*d*s, y-14*s], [x+14*d*s, y-12*s],
                         [x+24*d*s, y-2*s], [x+18*d*s, y+14*s], [x-16*d*s, y+14*s]], dtype=np.int32)
        cv2.fillPoly(img, [body], CEStyle.BG_WHITE)
        cv2.polylines(img, [body.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2.8*s)), cv2.LINE_8)
        hx, hy = int(x + 14*d*s), int(y - 24*s)
        cv2.circle(img, (hx, hy), int(12*s), CEStyle.BG_WHITE, -1)
        cv2.circle(img, (hx, hy), int(12*s), CEStyle.INK_BLACK, max(2, int(2.8*s)))
        beak = np.array([[hx+10*d*s, hy-3*s], [hx+25*d*s, hy+1*s], [hx+10*d*s, hy+5*s]], dtype=np.int32)
        cv2.fillPoly(img, [beak], CEStyle.ORANGE)
        cv2.polylines(img, [beak.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(2*s)))
        cv2.circle(img, (int(hx+4*d*s), int(hy-3*s)), max(2, int(2.2*s)), CEStyle.INK_BLACK, -1)
        for fx in (x - 5*d*s, x + 7*d*s):
            cv2.line(img, (int(fx), int(y+14*s)), (int(fx), int(y+24*s)), CEStyle.ORANGE, max(2, int(2.5*s)))
            cv2.line(img, (int(fx), int(y+24*s)), (int(fx+8*d*s), int(y+24*s)), CEStyle.ORANGE, max(2, int(2.5*s)))
        if has_mug:
            mx, my = int(x + 2*d*s), int(y + 4*s)
            cv2.rectangle(img, (mx-6, my-8), (mx+6, my+6), CEStyle.YELLOW, -1)
            cv2.rectangle(img, (mx-6, my-8), (mx+6, my+6), CEStyle.INK_BLACK, 2)

    @staticmethod
    def mount_stupid_curve(img: np.ndarray, tr: PaintTextRenderer, rect: Tuple[int, int, int, int],
                           progress: float = 1.0, show_labels: bool = True, highlight_stage: Optional[str] = None,
                           seed: int = 50, character_on_peak: bool = False):
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        PaintPrimitives.arrow(img, (x0, y1), (x0, y0), color=CEStyle.INK_BLACK, thickness=4, head_len=16, seed=seed)
        PaintPrimitives.arrow(img, (x0, y1), (x1, y1), color=CEStyle.INK_BLACK, thickness=4, head_len=16, seed=seed+1)
        tr.draw_text(img, "Confidence", (x0 - 18, y0 - 28), size=24, bold=True, anchor="center", align="center")
        tr.draw_text(img, "Competence (Actual Skill)", ((x0 + x1)//2, y1 + 36), size=25, bold=True, anchor="center")

        def curve_fn(t):
            if t < 0.14:
                val = 0.08 + 0.82 * math.sin((t / 0.14) * math.pi / 2)
            elif t < 0.34:
                u = (t - 0.14) / 0.20
                val = 0.90 - 0.68 * (0.5 - 0.5 * math.cos(u * math.pi))
            else:
                u = (t - 0.34) / 0.66
                val = 0.22 + 0.52 * (1 - math.exp(-2.6 * u)) / (1 - math.exp(-2.6))
            return float(np.clip(val, 0.08, 0.95))

        ts = np.linspace(0.02, 0.96, 120)
        n_draw = max(2, int(len(ts) * np.clip(progress, 0.0, 1.0)))
        pts = [(x0 + t * w, y1 - curve_fn(t) * h) for t in ts[:n_draw]]

        if len(pts) > 2:
            poly = np.array([(pts[0][0], y1)] + pts + [(pts[-1][0], y1)], dtype=np.int32)
            cv2.fillPoly(img, [poly], (252, 245, 238))
            PaintPrimitives.arrow(img, (x0, y1), (x0, y0), color=CEStyle.INK_BLACK, thickness=4, head_len=16, seed=seed)
            PaintPrimitives.arrow(img, (x0, y1), (x1, y1), color=CEStyle.INK_BLACK, thickness=4, head_len=16, seed=seed+1)

        PaintPrimitives.wobbly_polyline(img, pts, color=CEStyle.BLUE, thickness=6, seed=seed+2, amp=0.9)

        def pt_at(t):
            return (int(x0 + t * w), int(y1 - curve_fn(t) * h))

        if show_labels:
            ms_off = (128, 44) if character_on_peak else (82, -36)
            stages = [
                (0.14, "Mount Stupid", ms_off, CEStyle.RED, "mount_stupid"),
                (0.35, "Valley of\nDespair", (0, 44), CEStyle.BLUE, "valley"),
                (0.64, "Slope of\nEnlightenment", (-20, -64), CEStyle.GREEN, "slope"),
                (0.90, "Plateau of\nSustainability", (-12, -58), CEStyle.INK_BLACK, "plateau"),
            ]
            for t_s, lbl, off, col, key in stages:
                if progress >= t_s:
                    sx, sy = pt_at(t_s)
                    cv2.circle(img, (sx, sy), 7, col, -1)
                    is_hl = (highlight_stage == key)
                    tr.draw_text(img, lbl, (sx + off[0], sy + off[1]), size=20 if not is_hl else 22,
                                 color=col, bold=True, anchor="center",
                                 bg_fill=CEStyle.YELLOW if is_hl else CEStyle.BG_WHITE,
                                 border_color=col if is_hl else None, padding=5)
        return pt_at

    @staticmethod
    def actual_1999_quartile_chart(img: np.ndarray, tr: PaintTextRenderer, rect: Tuple[int, int, int, int],
                                   progress: float = 1.0, highlight_gap: bool = True, seed: int = 99):
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        PaintPrimitives.wobbly_rect(img, x0, y0, x1, y1, fill=(252, 252, 252), outline=CEStyle.INK_BLACK, thickness=3, seed=seed)
        for pct in (25, 50, 75):
            gy = int(y1 - (pct / 100.0) * h)
            cv2.line(img, (x0, gy), (x1, gy), (220, 220, 220), 2)
            tr.draw_text(img, f"{pct}", (x0 - 28, gy), size=20, color=CEStyle.GRAY_DARK, anchor="center")
        tr.draw_text(img, "Percentile\n(0-100)", (x0 - 95, (y0 + y1)//2), size=22, bold=True, anchor="center")

        xs_frac = [0.16, 0.39, 0.62, 0.85]
        q_labels = ["Bottom 25%\n(Q1)", "2nd Quartile\n(Q2)", "3rd Quartile\n(Q3)", "Top 25%\n(Q4)"]
        actual_vals = [12, 37, 63, 86]
        est_vals = [62, 64, 66, 68]

        def xy(xf, val):
            return (int(x0 + xf * w), int(y1 - (val / 100.0) * h))

        act_pts = [xy(xf, v) for xf, v in zip(xs_frac, actual_vals)]
        est_pts = [xy(xf, v) for xf, v in zip(xs_frac, est_vals)]

        for xf, ql in zip(xs_frac, q_labels):
            tr.draw_text(img, ql, (int(x0 + xf * w), y1 + 36), size=20, bold=True, anchor="center")

        n_pts = max(1, min(4, int(round(progress * 4))))
        if n_pts >= 2:
            PaintPrimitives.wobbly_polyline(img, act_pts[:n_pts], color=CEStyle.BLUE, thickness=5, seed=seed+2)
            PaintPrimitives.wobbly_polyline(img, est_pts[:n_pts], color=CEStyle.RED, thickness=5, seed=seed+3)
        for i in range(n_pts):
            cv2.circle(img, act_pts[i], 8, CEStyle.BLUE, -1)
            cv2.circle(img, est_pts[i], 8, CEStyle.RED, -1)

        tr.draw_text(img, "--- Actual Test Score", (x0 + 165, y0 + 28), size=21, color=CEStyle.BLUE, bold=True, anchor="center", bg_fill=CEStyle.BG_WHITE, padding=4)
        tr.draw_text(img, "--- Perceived Ability", (x0 + 165, y0 + 62), size=21, color=CEStyle.RED, bold=True, anchor="center", bg_fill=CEStyle.BG_WHITE, padding=4)

        if highlight_gap and progress >= 0.85:
            ax, ay = act_pts[0]
            ex, ey = est_pts[0]
            PaintPrimitives.arrow(img, (ax + 16, ay - 6), (ex + 16, ey + 6), color=CEStyle.ORANGE, thickness=4, head_len=14, seed=seed+10)
            tr.draw_text(img, "12th -> 62nd!\n(+50 pt delusion)", (ax + 145, (ay + ey)//2 + 16),
                         size=20, color=CEStyle.RED, bold=True, anchor="center", bg_fill=CEStyle.YELLOW, border_color=CEStyle.RED, padding=6)
            ax4, ay4 = act_pts[3]
            ex4, ey4 = est_pts[3]
            tr.draw_text(img, "Experts: 86th actual\nvs 68th perceived", (ax4 - 95, ey4 + 78),
                         size=19, color=CEStyle.BLUE, bold=True, anchor="center", bg_fill=CEStyle.BG_WHITE, border_color=CEStyle.BLUE, padding=5)
            PaintPrimitives.arrow(img, (ax4 - 40, ey4 + 45), (ax4 - 6, ey4 + 10), color=CEStyle.BLUE, thickness=3, head_len=10, seed=seed+12)

    @staticmethod
    def bar_comparison(img: np.ndarray, tr: PaintTextRenderer, x0: int, y0: int, width: int,
                       bars: List[Tuple[str, float, Tuple[int, int, int]]], seed: int = 40):
        total_h = len(bars) * 120 + 20
        cv2.line(img, (x0, y0 + 25), (x0, y0 + total_h), CEStyle.INK_BLACK, 3)
        cv2.line(img, (x0 + width//2, y0 + 25), (x0 + width//2, y0 + total_h), CEStyle.GRAY_MID, 2)
        cv2.line(img, (x0 + width, y0 + 25), (x0 + width, y0 + total_h), CEStyle.GRAY_MID, 2)
        for frac, lbl in [(0.0, "0%"), (0.5, "50% (Avg)"), (1.0, "100%")]:
            tr.draw_text(img, lbl, (x0 + int(width * frac), y0), size=20, color=CEStyle.GRAY_DARK, bold=True)

        for i, (label, frac, color) in enumerate(bars):
            by = y0 + 46 + i * 116
            tr.draw_text(img, label, (x0 + 6, by), size=23, bold=True, color=color, anchor="top_left", align="left")
            bar_top = by + 42
            bar_bot = bar_top + 48
            PaintPrimitives.wobbly_rect(img, x0, bar_top, x0 + int(width * frac), bar_bot, fill=color, thickness=4, seed=seed+i)

    @staticmethod
    def venn_diagram(img: np.ndarray, tr: PaintTextRenderer, cx: int, cy: int, r: int,
                     left_label: str, right_label: str, mid_label: str):
        off = int(r * 0.58)
        lx, rx = cx - off, cx + off
        ov1 = img.copy()
        cv2.circle(ov1, (lx, cy), r, (245, 225, 190), -1)
        cv2.addWeighted(ov1, 0.72, img, 0.28, 0, img)
        ov2 = img.copy()
        cv2.circle(ov2, (rx, cy), r, (210, 240, 200), -1)
        cv2.addWeighted(ov2, 0.65, img, 0.35, 0, img)
        cv2.circle(img, (lx, cy), r, CEStyle.INK_BLACK, 4)
        cv2.circle(img, (rx, cy), r, CEStyle.INK_BLACK, 4)
        tr.draw_text(img, left_label, (lx - int(r*0.36), cy), size=23, bold=True)
        tr.draw_text(img, right_label, (rx + int(r*0.36), cy), size=23, bold=True)
        tr.draw_text(img, mid_label, (cx, cy), size=20, color=CEStyle.RED, bold=True,
                     bg_fill=CEStyle.YELLOW, border_color=CEStyle.RED, padding=6)

    @staticmethod
    def tier_list(img: np.ndarray, tr: PaintTextRenderer, rect: Tuple[int, int, int, int],
                  tiers: List[Tuple[str, Tuple[int, int, int], List[str]]], seed: int = 80):
        x0, y0, x1, y1 = rect
        n = len(tiers)
        row_h = (y1 - y0) // max(1, n)
        for i, (t_lbl, t_col, items) in enumerate(tiers):
            ry0, ry1 = y0 + i * row_h, y0 + (i + 1) * row_h
            PaintPrimitives.wobbly_rect(img, x0, ry0, x0 + 70, ry1, fill=t_col, thickness=3, seed=seed+i)
            PaintPrimitives.wobbly_rect(img, x0 + 70, ry0, x1, ry1, fill=(248, 248, 248), thickness=3, seed=seed+20+i)
            tr.draw_text(img, t_lbl, (x0 + 35, (ry0 + ry1)//2), size=28, bold=True)
            cursor_x = x0 + 88
            for it in items:
                _, iw, _ = tr.measure_multiline(it, size=20, bold=True)
                box_w = iw + 16
                if cursor_x + box_w <= x1 - 12:
                    tr.draw_text(img, it, (cursor_x + iw // 2 + 4, (ry0 + ry1)//2), size=20, bold=True,
                                 bg_fill=CEStyle.BG_WHITE, border_color=CEStyle.INK_BLACK, padding=6)
                    cursor_x += box_w + 18

    @staticmethod
    def desk_with_laptop(img: np.ndarray, x: int, y: int, s: float = 1.0, seed: int = 90):
        PaintPrimitives.wobbly_rect(img, int(x-88*s), int(y+14*s), int(x+88*s), int(y+88*s), fill=(225, 212, 195), thickness=3, seed=seed+3)
        PaintPrimitives.wobbly_rect(img, int(x-108*s), int(y), int(x+108*s), int(y+16*s), fill=CEStyle.BROWN, thickness=3, seed=seed)
        PaintPrimitives.wobbly_polyline(img, [(x-88*s, y+16*s), (x-88*s, y+95*s)], CEStyle.INK_BLACK, max(2, int(3.5*s)), seed=seed+1)
        PaintPrimitives.wobbly_polyline(img, [(x+88*s, y+16*s), (x+88*s, y+95*s)], CEStyle.INK_BLACK, max(2, int(3.5*s)), seed=seed+2)
        lap = np.array([[x+15*s, y], [x+70*s, y], [x+88*s, y-42*s], [x+33*s, y-42*s]], dtype=np.int32)
        cv2.fillPoly(img, [lap], CEStyle.GRAY_LIGHT)
        cv2.polylines(img, [lap.reshape(-1,1,2)], True, CEStyle.INK_BLACK, max(2, int(3*s)))


# =============================================================================
# 6. CAMERA FX, TRANSITIONS, STORYBOARD INSPECTOR & QUALITY CONTROL SUITE
# =============================================================================
class CameraFX:
    @staticmethod
    def zoom_punch(frame: np.ndarray, zoom: float = 1.0, center: Optional[Tuple[float, float]] = None,
                   shake_amp: float = 0.0, shake_seed: int = 0) -> np.ndarray:
        if zoom == 1.0 and shake_amp == 0.0:
            return frame
        h, w = frame.shape[:2]
        cx, cy = center if center else (w / 2.0, h / 2.0)
        dx, dy = 0.0, 0.0
        if shake_amp > 0:
            rng = np.random.default_rng(shake_seed)
            dx = float(rng.uniform(-shake_amp, shake_amp))
            dy = float(rng.uniform(-shake_amp, shake_amp))
        M = np.array([
            [zoom, 0.0, (w / 2.0) - zoom * cx + dx],
            [0.0, zoom, (h / 2.0) - zoom * cy + dy]
        ], dtype=np.float32)
        return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_NEAREST if zoom > 1.3 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=CEStyle.BG_WHITE)


@dataclass
class SceneBeat:
    name: str
    duration: float
    narration: str
    render_fn: Callable[[np.ndarray, float, int, PaintTextRenderer], Optional[np.ndarray]]


class VideoDirector:
    def __init__(self, width: int = 1280, height: int = 720, fps: int = 24, font_dir: str = "./assets/fonts"):
        self.width = width
        self.height = height
        self.fps = fps
        self.font_mgr = GoogleFontManager(font_dir=font_dir)
        self.font_mgr.download_all()
        self.tr = PaintTextRenderer(self.font_mgr)
        self.beats: List[SceneBeat] = []

    def add_beat(self, name: str, duration: float, narration: str, render_fn):
        self.beats.append(SceneBeat(name=name, duration=duration, narration=narration, render_fn=render_fn))

    def render_video(self, out_mp4: str, storyboard_path: str, show_subtitles: bool = True) -> Dict:
        vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.width, self.height))
        keyframes: List[Tuple[str, float, str, np.ndarray]] = []
        total_frames = 0
        t_cursor = 0.0

        for idx, beat in enumerate(self.beats):
            n_frames = max(1, int(round(beat.duration * self.fps)))
            mid_f = int(n_frames * 0.78)
            for f in range(n_frames):
                prog = f / max(1, n_frames - 1)
                frame = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
                out_frame = beat.render_fn(frame, prog, f, self.tr)
                if out_frame is not None:
                    frame = out_frame
                if show_subtitles and beat.narration:
                    self.tr.draw_text(frame, beat.narration, (self.width // 2, self.height - 40),
                                      size=21, color=CEStyle.INK_BLACK, bold=False,
                                      max_width=self.width - 140, anchor="center",
                                      bg_fill=(250, 250, 240), border_color=CEStyle.INK_BLACK, padding=7)
                vw.write(frame)
                total_frames += 1
                if f == mid_f:
                    keyframes.append((f"S{idx+1}: {beat.name}", t_cursor + beat.duration * 0.78, beat.narration, frame.copy()))
            t_cursor += beat.duration
        vw.release()

        sb_img = self.build_storyboard(keyframes, storyboard_path)
        qc = self.run_qc(keyframes)
        return {"video_path": out_mp4, "storyboard_path": storyboard_path,
                "total_frames": total_frames, "duration_sec": t_cursor,
                "keyframes": keyframes, "storyboard_img": sb_img, "qc": qc}

    def build_storyboard(self, keyframes: List[Tuple[str, float, str, np.ndarray]], out_path: str, cols: int = 2) -> np.ndarray:
        n = len(keyframes)
        rows = math.ceil(n / cols)
        tw, th = 620, 349
        pad_x, pad_y = 26, 54
        sheet_w = cols * tw + (cols + 1) * pad_x
        sheet_h = rows * (th + pad_y) + 80
        sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)

        font_label = "System Fallback (Offline)" if self.font_mgr.using_fallback else "Comic Relief (Google Fonts)"
        self.tr.draw_text(sheet, f"STORYBOARD INSPECTION SHEET ({n} SCENES) | Font: {font_label}",
                          (sheet_w // 2, 34), size=24, bold=True, anchor="center")

        for i, (title, ts, narr, kf) in enumerate(keyframes):
            r, c = i // cols, i % cols
            px = pad_x + c * (tw + pad_x)
            py = 70 + r * (th + pad_y)
            thumb = cv2.resize(kf, (tw, th), interpolation=cv2.INTER_AREA)
            sheet[py:py+th, px:px+tw] = thumb
            cv2.rectangle(sheet, (px, py), (px + tw, py + th), CEStyle.INK_BLACK, 2)
            self.tr.draw_text(sheet, f"{title}  [{ts:.1f}s]", (px + 8, py + th + 12),
                              size=18, bold=True, anchor="top_left", align="left")
        cv2.imwrite(out_path, sheet)
        return sheet

    @staticmethod
    def run_qc(keyframes: List[Tuple[str, float, str, np.ndarray]]) -> List[Dict]:
        report = []
        for title, ts, narr, kf in keyframes:
            white_ratio = float(np.mean(np.all(kf > 240, axis=2)))
            ink_ratio = float(np.mean(np.all(kf < 40, axis=2)))
            border_ink = float(np.mean(np.all(kf[:, :6] < 60, axis=2) | np.all(kf[:, -6:] < 60, axis=2)))
            report.append({
                "scene": title,
                "whitespace_pct": round(white_ratio * 100, 1),
                "ink_pct": round(ink_ratio * 100, 1),
                "edge_clip_pct": round(border_ink * 100, 3),
                "status": "OK" if white_ratio > 0.55 and border_ink < 0.02 else "CHECK",
            })
        return report


def generate_kit_showcase(tr: PaintTextRenderer, out_path: str) -> np.ndarray:
    sheet = np.full((920, 1400, 3), 255, dtype=np.uint8)
    tr.draw_text(sheet, "CASUALLY EXPLAINED SUITE V2 — FUNNY CHARACTER & KIT CATALOG", (700, 36), size=28, bold=True)

    jamie = StickCharacterRig.narrator_preset()
    row1 = [
        (110, 200, jamie, "smile", "arms_wide", None, 0.0, 0.0, False, "Jamie: vacant"),
        (280, 200, jamie, "o_O", "wtf", None, -0.06, 0.0, False, "o_O + wtf"),
        (450, 200, jamie, "derp", "shrug", None, 0.05, 0.0, False, "wall-eyed derp"),
        (620, 200, jamie, "smug", "point_right", "pointer", 0.0, 0.7, False, "3/4 turn + smug"),
        (790, 200, jamie, "stressed", "slump", None, 0.0, 0.0, False, "stressed eyebags"),
        (960, 200, jamie, "sad", "slump", None, 0.0, 0.0, True, "crying tears"),
        (1130, 200, jamie, "shock", "wtf", None, 0.07, 0.0, False, "shock + tilt"),
        (1300, 200, jamie, "dead", "facepalm", None, 0.0, 0.0, False, "dead + facepalm"),
    ]
    for x, y, sp, ex, po, pr, tl, fd, trs, lbl in row1:
        StickCharacterRig.draw(sheet, x, y, scale=0.72, spec=sp, expr=ex, pose=po, prop=pr, head_tilt=tl, face_dir=fd, tears=trs)
        tr.draw_text(sheet, lbl, (x, 305), size=16, bold=True)

    row2 = [
        (120, 480, StickCharacterRig.npc_prof_preset(), "o_O", "hold_right", "clipboard", "NPC Prof"),
        (310, 480, StickCharacterRig.npc_bro_preset(), "smile", "celebrate", "trophy", "NPC Bro"),
        (500, 480, StickCharacterRig.npc_female_preset(), "smile", "hands_hips", None, "NPC Female"),
        (690, 480, StickCharacterRig.npc_suit_preset(), "smug", "arms_wide", None, "NPC Suit"),
        (880, 480, StickCharacterRig.npc_dunce_preset(), "derp", "shrug", None, "NPC Dunce"),
    ]
    for x, y, sp, ex, po, pr, lbl in row2:
        StickCharacterRig.draw(sheet, x, y, scale=0.72, spec=sp, expr=ex, pose=po, prop=pr)
        tr.draw_text(sheet, lbl, (x, 585), size=16, bold=True)

    StickCharacterRig.draw(sheet, 1095, 455, scale=0.68, spec=jamie, expr="smug", pose="typing")
    ExplainerKit.desk_with_laptop(sheet, 1130, 465, s=0.9)
    ExplainerKit.duck_cameo(sheet, 1275, 520, s=1.0, facing=-1, has_mug=True)
    PaintPrimitives.lightbulb(sheet, 1275, 415, s=0.9, lit=True)
    tr.draw_text(sheet, "Desk + Duck Cameo + Props", (1165, 585), size=16, bold=True)

    ExplainerKit.tier_list(sheet, tr, (70, 645, 720, 880), [
        ("S", CEStyle.RED, ["Actual Experts", "Testing Yourself"]),
        ("C", CEStyle.YELLOW, ["Reading 1 Wiki Page"]),
        ("F", CEStyle.SKY_BLUE, ["Lemon Juice Invis."]),
    ])
    PaintPrimitives.speech_bubble(sheet, tr, "Speech Bubble\nCallout!", (940, 710), (830, 825), size=21)
    PaintPrimitives.speech_bubble(sheet, tr, "Thought Bubble\nGag...", (1215, 710), (1120, 835), size=21, style="thought")
    tr.draw_text(sheet, "Tier List Kit + Speech/Thought Bubbles", (1050, 885), size=18, bold=True)

    cv2.imwrite(out_path, sheet)
    return sheet


# =============================================================================
# 7. MAIN: DUNNING-KRUGER EFFECT VIDEO + THUMBNAIL + STORYBOARD + KIT
# =============================================================================
def build_dunning_kruger_video(out_dir: str = "./ce_dunning_kruger_out") -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    vd = VideoDirector(width=1280, height=720, fps=24, font_dir=os.path.join(out_dir, "fonts"))
    jamie = StickCharacterRig.narrator_preset()
    prof = StickCharacterRig.npc_prof_preset()
    bro = StickCharacterRig.npc_bro_preset()
    robber = CharacterSpec(skin=CEStyle.SKIN_WHITE, hair_style="chaotic_scribble", hair_color=CEStyle.INK_BLACK, seed=77)

    def s1_intro(f, p, fn, tr):
        talk = CharacterAnimator.lip_sync(fn, speed=4, active=p < 0.85)
        blink = CharacterAnimator.auto_blink(fn)
        if p < 0.55:
            tr.draw_text(f, "The Dunning-Kruger Effect", (640, 88), size=52, bold=True)
            tr.draw_text(f, "(Casually Explained)", (640, 145), size=30, color=CEStyle.GRAY_DARK)
            StickCharacterRig.draw(f, 640, 445, scale=1.18, spec=jamie, expr="smile", pose="arms_wide", talk_open=talk, blink=blink)
            ExplainerKit.duck_cameo(f, 820, 505, s=1.05, facing=-1, has_mug=True)
        else:
            StickCharacterRig.draw(f, 640, 520, scale=1.55, spec=jamie, expr="smile", pose="idle", talk_open=False, blink=blink, gaze=(0.15, 0.0))
            f = CameraFX.zoom_punch(f, zoom=1.65, center=(640, 335))
        return f
    vd.add_beat("Intro Hook", 4.0, "Welcome back. Today: the Dunning-Kruger Effect—or as Reddit calls it, everyone you disagree with.", s1_intro)

    def s2_lemon_robber(f, p, fn, tr):
        tr.draw_text(f, "1995: The Origin Story", (640, 58), size=40, bold=True)
        PaintPrimitives.wobbly_rect(f, 830, 175, 1185, 565, fill=CEStyle.GRAY_LIGHT, thickness=4, seed=11)
        tr.draw_text(f, "BANK", (1008, 215), size=34, bold=True)
        PaintPrimitives.wobbly_rect(f, 855, 275, 920, 310, fill=CEStyle.GRAY_DARK, thickness=3, seed=12)
        cv2.circle(f, (852, 293), 8, CEStyle.RED, -1)
        tr.draw_text(f, "CCTV (4K)", (895, 254), size=20, color=CEStyle.RED, bold=True)
        for k in range(8):
            x_a = int(848 - k * 42)
            y_a = int(294 + k * 6)
            cv2.line(f, (x_a, y_a), (x_a - 22, y_a + 3), CEStyle.RED, 3)

        StickCharacterRig.draw(f, 440, 445, scale=1.05, spec=robber, expr="derp", pose="hold_right",
                               prop="lemon", face_dir=0.45, head_tilt=-0.05, talk_open=CharacterAnimator.lip_sync(fn, 5))
        for dx, dy, rad in [(402, 346, 6), (478, 356, 5), (492, 376, 6)]:
            cv2.circle(f, (dx, dy), rad, CEStyle.YELLOW, -1)
            cv2.circle(f, (dx, dy), rad, CEStyle.INK_BLACK, 2)

        PaintPrimitives.arrow(f, (280, 265), (392, 338), color=CEStyle.ORANGE, thickness=4)
        tr.draw_text(f, '"invisible ink!"', (215, 232), size=28, color=CEStyle.ORANGE, bold=True)
        if p > 0.45:
            PaintPrimitives.speech_bubble(f, tr, "Sir, we can\nliterally see you.", (1010, 435), (860, 315), size=24, max_width=240)
            PaintPrimitives.red_circle_highlight(f, 440, 340, 88, 88, progress=min(1.0, (p-0.45)*2.2))
        return f
    vd.add_beat("Lemon Juice Robber", 5.0, "In 1995, a man rubbed lemon juice on his face to rob two banks because he thought it made him invisible to cameras.", s2_lemon_robber)

    def s3_cornell_study(f, p, fn, tr):
        tr.draw_text(f, "Cornell University (1999)", (640, 55), size=40, bold=True)
        StickCharacterRig.draw(f, 220, 465, scale=1.05, spec=prof, expr="o_O", pose="hold_right", prop="clipboard",
                               face_dir=0.65, talk_open=CharacterAnimator.lip_sync(fn, 5))
        PaintPrimitives.wobbly_rect(f, 460, 115, 1120, 305, fill=CEStyle.BG_WHITE, thickness=4, seed=21)
        tr.draw_text(f, "Today's Tests:\n1. Humor   2. Logic   3. Grammar", (790, 168), size=26, bold=True)
        tr.draw_text(f, '"Rate how well you did vs. everyone else"', (790, 262), size=23, color=CEStyle.BLUE)
        exprs = ["derp", "smile", "o_O"]
        poses = ["celebrate", "wtf", "hands_hips"]
        for idx, sx in enumerate([540, 790, 1040]):
            StickCharacterRig.draw(f, sx, 545, scale=0.76, spec=StickCharacterRig.npc_plain_preset(310+idx),
                                   expr=exprs[idx], pose=poses[idx], head_tilt=(-0.05 if idx == 2 else 0.04))
            if p > 0.40:
                tr.draw_text(f, ['"10/10 nailed it"', '"definitely top 20%"', '"easy A+"'][idx],
                             (sx, 368), size=20, color=CEStyle.RED, bold=True, bg_fill=CEStyle.BG_WHITE, padding=3)
        return f
    vd.add_beat("1999 Cornell Study", 5.0, "Psychologists Dunning & Kruger tested undergrads on humor, logic, and grammar—and asked how well they thought they scored.", s3_cornell_study)

    def s4_mount_stupid(f, p, fn, tr):
        tr.draw_text(f, "The Curve Everyone Posts Online", (640, 52), size=38, bold=True)
        pt_at = ExplainerKit.mount_stupid_curve(f, tr, (180, 155, 1100, 550), progress=min(1.0, p * 1.15),
                                               highlight_stage="mount_stupid" if 0.25 < p < 0.6 else None)
        t_pos = min(0.58, 0.04 + p * 0.54)
        cx, cy = pt_at(t_pos)
        if t_pos < 0.20:
            StickCharacterRig.draw(f, cx, cy - 12, scale=0.44, spec=bro, expr="derp", pose="celebrate")
        else:
            StickCharacterRig.draw(f, cx, cy - 12, scale=0.44, spec=jamie,
                                   expr="shock" if t_pos < 0.35 else "stressed",
                                   pose="fall" if t_pos < 0.35 else "slump",
                                   tears=(t_pos >= 0.35))
            PaintPrimitives.sweat_drop(f, cx + 26, cy - 58, s=0.8)
        return f
    vd.add_beat("Mount Stupid Curve", 6.0, "The internet turned this into the 'Mount Stupid' graph: know a tiny bit, feel like a god, then crash into despair.", s4_mount_stupid)

    def s5_plot_twist(f, p, fn, tr):
        tr.draw_text(f, "Plot Twist:", (640, 52), size=44, color=CEStyle.RED, bold=True)
        ExplainerKit.mount_stupid_curve(f, tr, (310, 165, 1080, 525), progress=1.0, show_labels=True)
        if p > 0.25:
            PaintPrimitives.big_red_x(f, 695, 345, size=145, thickness=14)
            tr.draw_text(f, "NOT IN THE 1999 PAPER!", (695, 345), size=36, color=CEStyle.RED, bold=True,
                         bg_fill=CEStyle.YELLOW, border_color=CEStyle.RED, padding=10)
        StickCharacterRig.draw(f, 145, 470, scale=0.92, spec=jamie, expr="smug", pose="point_right",
                               face_dir=0.75, talk_open=CharacterAnimator.lip_sync(fn, 4))
        return f
    vd.add_beat("Mount Stupid Plot Twist", 4.5, "Plot twist: the viral 'Mount Stupid' peak isn't actually in Dunning and Kruger's original paper.", s5_plot_twist)

    def s6_real_chart(f, p, fn, tr):
        tr.draw_text(f, "What The Real 1999 Data Actually Shows", (640, 52), size=36, bold=True)
        ExplainerKit.actual_1999_quartile_chart(f, tr, (230, 130, 1090, 535), progress=min(1.0, p * 1.3), highlight_gap=True)
        return f
    vd.add_beat("Actual 1999 Chart", 5.5, "In the real data, the bottom 25% scored in the 12th percentile—but guessed they were in the 62nd!", s6_real_chart)

    def s7_who_ranked_higher(f, p, fn, tr):
        tr.draw_text(f, "Important Detail Everyone Misses", (640, 56), size=38, bold=True)
        ExplainerKit.bar_comparison(f, tr, 170, 125, 620, [
            ("Bottom Quartile guess: 62nd percentile", 0.62, CEStyle.RED),
            ("Top Quartile guess: 68th percentile", 0.68, CEStyle.BLUE),
        ])
        StickCharacterRig.draw(f, 1020, 445, scale=1.05, spec=jamie, expr="o_O", pose="wtf",
                               face_dir=-0.55, head_tilt=-0.05, talk_open=CharacterAnimator.lip_sync(fn, 5))
        if p > 0.45:
            PaintPrimitives.speech_bubble(f, tr, "Beginners didn't think they beat experts.\nThey just thought they were 'above average'.",
                                          (500, 520), (945, 345), size=23, max_width=520)
        return f
    vd.add_beat("Above Average Illusion", 5.0, "Notice that: beginners didn't think they beat experts—they just assumed they were comfortably 'above average.'", s7_who_ranked_higher)

    def s8_dual_burden(f, p, fn, tr):
        tr.draw_text(f, "The 'Dual Burden' Problem", (640, 58), size=40, bold=True)
        ExplainerKit.venn_diagram(f, tr, 565, 330, 152, "Skill to DO\nthe thing", "Skill to JUDGE\nthe thing", "SAME\nSKILL")
        StickCharacterRig.draw(f, 1030, 455, scale=1.0, spec=jamie, expr="stressed", pose="facepalm", head_tilt=0.05)
        return f
    vd.add_beat("The Dual Burden", 4.5, "The cruel irony: the exact skills you need to be good at something are the skills required to recognize you suck at it.", s8_dual_burden)

    def s9_how_to_escape(f, p, fn, tr):
        tr.draw_text(f, "How To Not Embarrass Yourself", (640, 58), size=38, bold=True)
        items = [
            "1. Measure your score objectively (don't guess)",
            "2. Ask someone way better than you",
            "3. Assume you're in Q1 until proven otherwise",
        ]
        for idx, item in enumerate(items):
            if p >= idx * 0.25:
                y = 200 + idx * 110
                PaintPrimitives.wobbly_rect(f, 145, y - 24, 193, y + 24, fill=CEStyle.GREEN, thickness=3, seed=60+idx)
                PaintPrimitives.wobbly_polyline(f, [(155, y + 2), (165, y + 14), (184, y - 12)],
                                                color=CEStyle.BG_WHITE, thickness=5, seed=70+idx, amp=0.3)
                tr.draw_text(f, item, (220, y - 16), size=27, bold=True, anchor="top_left", align="left")
        StickCharacterRig.draw(f, 1085, 460, scale=1.05, spec=jamie, expr="smile", pose="hold_right",
                               prop="mug", face_dir=-0.35, talk_open=CharacterAnimator.lip_sync(fn, 5))
        return f
    vd.add_beat("How To Escape", 4.5, "So how do you dodge it? Test yourself objectively, ask real experts, and assume you know less than you think.", s9_how_to_escape)

    def s10_outro(f, p, fn, tr):
        if p < 0.72:
            pt_at = ExplainerKit.mount_stupid_curve(f, tr, (200, 185, 810, 540), progress=1.0, show_labels=True,
                                                   highlight_stage="mount_stupid", character_on_peak=True)
            cx, cy = pt_at(0.14)
            StickCharacterRig.draw(f, cx, cy - 12, scale=0.45, spec=jamie, expr="derp", pose="celebrate")
            StickCharacterRig.draw(f, 1030, 445, scale=1.15, spec=jamie, expr="smile", pose="arms_wide", talk_open=CharacterAnimator.lip_sync(fn, 4))
            PaintPrimitives.speech_bubble(f, tr, "Anyway, I read 1 Wikipedia\narticle, so I'm a licensed\npsychologist now.",
                                          (980, 165), (1018, 250), size=23, max_width=320)
        else:
            StickCharacterRig.draw(f, 640, 520, scale=1.55, spec=jamie, expr="smile", pose="idle", talk_open=False)
            f = CameraFX.zoom_punch(f, zoom=1.65, center=(640, 330))
            tr.draw_text(f, "SUBSCRIBE?", (640, 585), size=42, color=CEStyle.RED, bold=True, bg_fill=CEStyle.BG_WHITE, border_color=CEStyle.INK_BLACK, padding=8)
        return f
    vd.add_beat("Outro Gag", 4.5, "Anyway, I read one Wikipedia article on psychology, so I'm basically a licensed therapist now. Thanks for watching.", s10_outro)

    res = vd.render_video(
        out_mp4=os.path.join(out_dir, "dunning_kruger_casually_explained.mp4"),
        storyboard_path=os.path.join(out_dir, "storyboard_dunning_kruger.png"),
        show_subtitles=True,
    )

    thumb = np.full((720, 1280, 3), 255, dtype=np.uint8)
    pt_at = ExplainerKit.mount_stupid_curve(thumb, vd.tr, (500, 215, 1195, 620), progress=1.0,
                                           show_labels=True, highlight_stage="mount_stupid", character_on_peak=True)
    cx, cy = pt_at(0.14)
    StickCharacterRig.draw(thumb, cx, cy - 12, scale=0.56, spec=bro, expr="derp", pose="celebrate")
    StickCharacterRig.draw(thumb, 210, 470, scale=1.45, spec=jamie, expr="o_O", pose="wtf", head_tilt=-0.05)
    vd.tr.draw_text(thumb, "DUNNING-KRUGER", (640, 68), size=66, bold=True, color=CEStyle.INK_BLACK)
    vd.tr.draw_text(thumb, "YOU ARE HERE", (cx + 225, cy - 95), size=32, bold=True, color=CEStyle.RED, bg_fill=CEStyle.YELLOW, border_color=CEStyle.RED, padding=8)
    PaintPrimitives.arrow(thumb, (cx + 108, cy - 82), (cx + 38, cy - 56), color=CEStyle.RED, thickness=6)
    thumb_path = os.path.join(out_dir, "thumbnail_dunning_kruger.png")
    cv2.imwrite(thumb_path, thumb)

    kit_path = os.path.join(out_dir, "kit_showcase.png")
    kit_img = generate_kit_showcase(vd.tr, kit_path)

    res["thumbnail_path"] = thumb_path
    res["thumbnail_img"] = thumb
    res["kit_path"] = kit_path
    res["kit_img"] = kit_img
    res["director"] = vd
    return res


def main():
    res = build_dunning_kruger_video("./ce_dunning_kruger_out")
    print(f"Video saved: {res['video_path']} ({os.path.getsize(res['video_path']):,} bytes)")
    print(f"Storyboard:  {res['storyboard_path']}")
    print(f"Thumbnail:   {res['thumbnail_path']}")
    print(f"Kit Sheet:   {res['kit_path']}")
    for row in res["qc"]:
        print(" ", row)
    return res


if __name__ == "__main__":
    main()
