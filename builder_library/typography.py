"""
Google Fonts auto-fetcher & cache (Bebas Neue, Inter variable, UnifrakturMaguntia,
Playfair Display, Crimson Text, Lora), progressive text renderers, and
editorial title/caption HUD overlays.
"""

import math
import os
import urllib.request

import cv2
import numpy as np

from .visual_core import (
    PIL_AVAILABLE,
    PIL_Image,
    ImageDraw,
    ImageFont,
    SceneType,
    blend_patch,
    ease_cosine,
    pil_to_cv2_patch,
    scale_factor,
)

_FONTS_DIR = os.path.join(os.getcwd(), "fonts")
_FONT_PATH_CACHE = {}
_FONT_OBJ_CACHE = {}
_OVERLAY_CACHE = {}
_SCRIM_MASK_CACHE = {}
_MEASURE_CTX = None
_FONTS_SYNCED = False

_FONT_URLS = {
    "BebasNeue-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/bebasneue/BebasNeue-Regular.ttf",
    "Inter[opsz,wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "UnifrakturMaguntia-Book.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/unifrakturmaguntia/UnifrakturMaguntia-Book.ttf",
    "PlayfairDisplay[wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    "CrimsonText-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/crimsontext/CrimsonText-Regular.ttf",
    "Lora[wght].ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf",
}

_STYLE_FONT_FILES = {
    "display": ("BebasNeue-Regular.ttf",),
    "bold": ("Inter-Bold.ttf", "Inter[opsz,wght].ttf"),
    "regular": ("Inter-Regular.ttf", "Inter[opsz,wght].ttf"),
    "blackletter": ("UnifrakturMaguntia-Book.ttf",),
    "editorial": ("PlayfairDisplay[wght].ttf",),
    "serif_body": ("CrimsonText-Regular.ttf",),
    "serif_modern": ("Lora[wght].ttf",),
}

_EXCLUDED_FONT_KEYWORDS = (
    "symbol", "emoji", "dingbat", "braille", "wingding", "webding",
    "lastresort", "math", "devanagari", "arabic", "hebrew", "cjk",
    "thai", "tamil", "khmer", "myanmar", "ethiopic", "armenian",
    "georgian", "tibetan", "keyboard", "stix",
)

_FONT_SEARCH_DIRS = (
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental",
    "/Library/Fonts", os.path.expanduser("~/Library/Fonts"),
    "/usr/share/fonts", "/usr/local/share/fonts", "C:\\Windows\\Fonts",
)

_EXACT_FALLBACK_FONTS = (
    "inter-bold.ttf", "inter-regular.ttf", "inter[opsz,wght].ttf",
    "dejavusans-bold.ttf", "liberationsans-bold.ttf", "freesansbold.ttf",
    "notosans-bold.ttf", "roboto-bold.ttf", "arialbd.ttf",
    "helveticaneue.ttc", "helvetica.ttc", "sfns.ttf", "arial.ttf",
)


def _is_valid_font_file(path):
    if not path or not os.path.exists(path) or os.path.getsize(path) < 1000:
        return False
    if PIL_AVAILABLE:
        try:
            ImageFont.truetype(path, 16)
        except Exception:
            return False
    return True


def _ensure_google_fonts():
    global _FONTS_SYNCED
    if _FONTS_SYNCED:
        return
    _FONTS_SYNCED = True
    try:
        os.makedirs(_FONTS_DIR, exist_ok=True)
    except Exception:
        return
    for fname, url in _FONT_URLS.items():
        target = os.path.join(_FONTS_DIR, fname)
        if _is_valid_font_file(target):
            continue
        tmp_path = f"{target}.tmp.{os.getpid()}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                data = resp.read()
            if len(data) > 1000:
                with open(tmp_path, "wb") as out:
                    out.write(data)
                if _is_valid_font_file(tmp_path):
                    os.replace(tmp_path, target)
                else:
                    os.remove(tmp_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


def get_measure_draw():
    global _MEASURE_CTX
    if _MEASURE_CTX is None and PIL_AVAILABLE:
        _MEASURE_CTX = ImageDraw.Draw(PIL_Image.new("RGBA", (10, 10)))
    return _MEASURE_CTX


def draw_shadowed_text(dr, xy, text, font, fill, shadow_offset=(2, 2), shadow_fill=(0, 0, 0, 220)):
    x, y = xy
    dr.text((x + shadow_offset[0], y + shadow_offset[1]), text, font=font, fill=shadow_fill)
    dr.text((x, y), text, font=font, fill=fill)


def find_best_font(style="bold"):
    if style in _FONT_PATH_CACHE:
        return _FONT_PATH_CACHE[style]

    _ensure_google_fonts()

    for cand_name in _STYLE_FONT_FILES.get(style, ("Inter[opsz,wght].ttf",)):
        local_cand = os.path.join(_FONTS_DIR, cand_name)
        if _is_valid_font_file(local_cand):
            _FONT_PATH_CACHE[style] = local_cand
            return local_cand

    if style in ("blackletter", "editorial", "serif_body", "serif_modern"):
        for fallback_style in ("editorial", "serif_modern", "serif_body", "bold", "regular"):
            for fb_name in _STYLE_FONT_FILES.get(fallback_style, ("Inter[opsz,wght].ttf",)):
                fb_cand = os.path.join(_FONTS_DIR, fb_name)
                if _is_valid_font_file(fb_cand):
                    _FONT_PATH_CACHE[style] = fb_cand
                    return fb_cand

    all_fonts = []
    for sdir in _FONT_SEARCH_DIRS:
        if os.path.exists(sdir):
            for root, _, files in os.walk(sdir):
                for f in files:
                    fl = f.lower()
                    if fl.endswith((".ttf", ".otf", ".ttc")) and not any(bad in fl for bad in _EXCLUDED_FONT_KEYWORDS):
                        all_fonts.append(os.path.join(root, f))

    by_base = {os.path.basename(p).lower(): p for p in all_fonts}
    for target in _EXACT_FALLBACK_FONTS:
        if target in by_base:
            _FONT_PATH_CACHE[style] = by_base[target]
            return by_base[target]

    chosen = all_fonts[0] if all_fonts else None
    _FONT_PATH_CACHE[style] = chosen
    return chosen


def _apply_variable_axes(font, size, weight):
    if not (hasattr(font, "get_variation_axes") and hasattr(font, "set_variation_by_axes")):
        return
    try:
        axes = font.get_variation_axes()
        if not axes:
            return
        vals = []
        for ax in axes:
            ax_name = ax.get("name", b"")
            if isinstance(ax_name, bytes):
                ax_name = ax_name.decode("latin1", errors="ignore")
            ax_l = ax_name.lower()
            ax_min = float(ax.get("minimum", 0.0))
            ax_max = float(ax.get("maximum", 1000.0))
            ax_def = float(ax.get("default", ax_min))
            if "weight" in ax_l or "wght" in ax_l:
                target_w = float(weight) if weight is not None else ax_def
                vals.append(max(ax_min, min(ax_max, target_w)))
            elif "optical" in ax_l or "opsz" in ax_l:
                vals.append(max(ax_min, min(ax_max, float(size))))
            else:
                vals.append(ax_def)
        font.set_variation_by_axes(vals)
    except Exception:
        pass


def get_modern_font(size=24, bold=True, display=False, style=None, weight=None):
    if not PIL_AVAILABLE:
        return None
    resolved_style = style or ("display" if display else ("bold" if bold else "regular"))
    resolved_weight = weight
    if resolved_weight is None and resolved_style in ("bold", "regular"):
        resolved_weight = 700 if (resolved_style == "bold" or bold) else 400

    key = (size, bold, display, resolved_style, resolved_weight)
    if key in _FONT_OBJ_CACHE:
        return _FONT_OBJ_CACHE[key]

    font_path = find_best_font(resolved_style)
    font = None
    if font_path and os.path.exists(font_path):
        try:
            font = ImageFont.truetype(font_path, size)
            _apply_variable_axes(font, size, resolved_weight)
        except Exception:
            font = None

    if font is None:
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None

    _FONT_OBJ_CACHE[key] = font
    return font


def draw_tracked_text(dr, xy, text, font, fill, tracking=0):
    x, y = xy
    if tracking <= 0 or len(text) <= 1:
        dr.text((x, y), text, font=font, fill=fill)
        return dr.textbbox((x, y), text, font=font)[2] - x
    cur_x = x
    for ch in text:
        dr.text((cur_x, y), ch, font=font, fill=fill)
        cur_x += (dr.textbbox((cur_x, y), ch, font=font)[2] - cur_x) + tracking
    return cur_x - x


def get_tracked_width(dr, text, font, tracking=0):
    if tracking <= 0 or len(text) <= 1:
        return dr.textbbox((0, 0), text, font=font)[2]
    total_w = 0
    for ch in text:
        total_w += dr.textbbox((0, 0), ch, font=font)[2] + tracking
    return max(0, total_w - tracking)


def wrap_text_lines(draw_ctx, text, font, max_width, max_lines=4, tracking=0):
    words = text.split()
    if not words:
        return []
    lines, curr = [], []
    for wd in words:
        test_l = " ".join(curr + [wd])
        test_w = (
            get_tracked_width(draw_ctx, test_l, font, tracking=tracking)
            if tracking > 0
            else draw_ctx.textbbox((0, 0), test_l, font=font)[2]
        )
        if test_w > max_width and curr:
            lines.append(" ".join(curr))
            curr = [wd]
        else:
            curr.append(wd)
    if curr:
        lines.append(" ".join(curr))
    return lines[:max_lines]


def calc_progressive_units(full_lines, mode, p):
    total_units = sum(len(l) for l in full_lines) if mode == "char" else len(" ".join(full_lines).split())
    return max(0, int(math.ceil(p * total_units))), total_units


def draw_progressive_lines(dr, full_lines, font, shown_count, mode, start_y, line_h, canvas_w,
                           shadow_offset=(2, 2), shadow_fill=(0, 0, 0, 220), main_fill=(255, 255, 255, 255),
                           cursor_gap_x=4, typing_active=False):
    cursor_pos = None
    rem = shown_count
    for i, full_line in enumerate(full_lines):
        full_lw = dr.textbbox((0, 0), full_line, font=font)[2]
        lx, ly = (canvas_w - full_lw) // 2, start_y + i * line_h
        if rem <= 0:
            if mode == "char" and i == 0 and shown_count == 0 and typing_active:
                cursor_pos = (lx, ly)
            break
        if mode == "char":
            take = min(len(full_line), rem)
            part = full_line[:take]
        else:
            line_words = full_line.split()
            take = min(len(line_words), rem)
            part = " ".join(line_words[:take])
        draw_shadowed_text(dr, (lx, ly), part, font, main_fill, shadow_offset=shadow_offset, shadow_fill=shadow_fill)
        pw = dr.textbbox((0, 0), part, font=font)[2] if part else 0
        cursor_pos = (lx + pw + cursor_gap_x, ly)
        rem -= take
    return cursor_pos


def _compute_overlay_fade(t_rel, sc_dur, delay=0.18, fade_in=0.38, max_hold=3.8, fade_out=0.45):
    if sc_dur < 1.5:
        return 1.0
    in_end = delay + fade_in
    out_end = min(sc_dur - 0.15, in_end + max_hold + fade_out)
    out_start = max(in_end + 0.35, out_end - fade_out)
    if t_rel < delay or t_rel > out_end:
        return 0.0
    if t_rel < in_end:
        return ease_cosine((t_rel - delay) / max(1e-4, fade_in))
    if t_rel <= out_start:
        return 1.0
    return ease_cosine((out_end - t_rel) / max(1e-4, out_end - out_start))


def render_title_header(canvas, header_text, sub_header="", t_rel=1.0, sc_dur=6.0):
    header_text = str(header_text or "").strip()
    sub_header = str(sub_header or "").strip()
    if not header_text and not sub_header:
        return

    alpha_fade = _compute_overlay_fade(t_rel, sc_dur, delay=0.12, fade_in=0.35, max_hold=3.6, fade_out=0.45)
    if alpha_fade <= 0.01:
        return

    h, w = canvas.shape[:2]
    scale = scale_factor(w, h, min_scale=0.45)
    cache_key = ("archival_header_v4", w, h, header_text, sub_header)
    font_head = get_modern_font(size=max(22, int(38 * scale)), style="editorial", weight=800)
    font_sub = get_modern_font(size=max(14, int(20 * scale)), style="serif_modern", weight=500)

    if PIL_AVAILABLE and font_head and cache_key not in _OVERLAY_CACHE:
        try:
            dr_m = get_measure_draw()
            pad_x, pad_y = int(26 * scale), int(15 * scale)
            bar_w = max(4, int(6 * scale))
            tracking_head = max(1, int(2 * scale))
            max_card_w = int(w * 0.84)
            max_inner_w = max_card_w - pad_x * 2 - bar_w - int(16 * scale)

            head_upper = header_text.upper()
            head_lines = wrap_text_lines(dr_m, head_upper, font_head, max_inner_w, max_lines=2, tracking=tracking_head) if head_upper else []
            sub_lines = wrap_text_lines(dr_m, sub_header, font_sub, max_inner_w, max_lines=2) if sub_header else []

            w1 = max((get_tracked_width(dr_m, ln, font_head, tracking=tracking_head) for ln in head_lines), default=0)
            w2 = max((dr_m.textbbox((0, 0), ln, font=font_sub)[2] for ln in sub_lines), default=0)
            card_w = min(max_card_w, max(w1, w2) + pad_x * 2 + bar_w + int(18 * scale))

            line1_h = max(int(44 * scale), dr_m.textbbox((0, 0), "Ag", font=font_head)[3] + int(8 * scale)) if head_lines else 0
            line2_h = max(int(26 * scale), dr_m.textbbox((0, 0), "Ag", font=font_sub)[3] + int(6 * scale)) if sub_lines else 0
            gap_h = int(6 * scale) if (head_lines and sub_lines) else 0
            card_h = pad_y * 2 + len(head_lines) * line1_h + gap_h + len(sub_lines) * line2_h

            card = PIL_Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(card)
            rad = max(4, int(6 * scale))
            dr.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=(9, 10, 14, 228))
            dr.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=(255, 255, 255, 68), width=1)
            dr.rectangle([0, int(6 * scale), bar_w, card_h - int(6 * scale)], fill=(255, 255, 255, 255))

            tx, ty = bar_w + pad_x, pad_y - int(3 * scale)
            for ln in head_lines:
                draw_tracked_text(dr, (tx, ty), ln, font=font_head, fill=(255, 255, 255, 255), tracking=tracking_head)
                ty += line1_h
            if head_lines and sub_lines:
                ty += gap_h
            for ln in sub_lines:
                dr.text((tx, ty), ln, font=font_sub, fill=(224, 226, 232, 245))
                ty += line2_h

            patch_bgr, alpha_mask = pil_to_cv2_patch(card)
            _OVERLAY_CACHE[cache_key] = (patch_bgr, alpha_mask, int(48 * scale), int(34 * scale))
        except Exception:
            pass

    if cache_key in _OVERLAY_CACHE:
        patch_bgr, alpha_mask, ox, oy = _OVERLAY_CACHE[cache_key]
        blend_patch(canvas, patch_bgr, alpha_mask * alpha_fade, ox - int((1.0 - alpha_fade) * 18.0 * scale), oy)


def _get_cached_scrim_mask(sh, sw):
    key = (sh, sw)
    if key not in _SCRIM_MASK_CACHE:
        y_lin = np.linspace(0, 1, sh, dtype=np.float32)[:, None, None]
        x_lin = np.linspace(1, 0, sw, dtype=np.float32)[None, :, None]
        cached = ((y_lin ** 1.6) * (x_lin ** 1.3) * 0.70).astype(np.float32)
        _SCRIM_MASK_CACHE[key] = np.repeat(cached, 3, axis=2)
    return _SCRIM_MASK_CACHE[key]


def render_photo_caption(canvas, caption_text, caption_tag="", t_rel=1.0, sc_dur=6.0):
    caption_text = str(caption_text or "").strip()
    caption_tag = str(caption_tag or "").strip()
    if not caption_text and not caption_tag:
        return

    alpha_fade = _compute_overlay_fade(t_rel, sc_dur, delay=0.22, fade_in=0.38, max_hold=3.6, fade_out=0.45)
    if alpha_fade <= 0.01:
        return

    h, w = canvas.shape[:2]
    scale = scale_factor(w, h, min_scale=0.45)
    scrim_h, scrim_w = min(h, int(190 * scale)), min(w, int(w * 0.68))
    scrim_y1 = max(0, h - scrim_h)
    base_scrim = _get_cached_scrim_mask(h - scrim_y1, scrim_w)
    mult = np.clip((1.0 - base_scrim * alpha_fade) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.multiply(canvas[scrim_y1:h, 0:scrim_w], mult, dst=canvas[scrim_y1:h, 0:scrim_w], scale=1.0 / 255.0)

    cache_key = ("archival_caption_v4", w, h, caption_text, caption_tag)
    font_tag = get_modern_font(size=max(11, int(14 * scale)), bold=True)
    font_cap = get_modern_font(size=max(15, int(24 * scale)), style="serif_modern", weight=500)

    if PIL_AVAILABLE and font_cap and cache_key not in _OVERLAY_CACHE:
        try:
            dr_m = get_measure_draw()
            max_text_w = int(w * 0.60)
            lines = wrap_text_lines(dr_m, caption_text, font_cap, max_text_w, max_lines=2) if caption_text else []
            line_h = max(int(31 * scale), dr_m.textbbox((0, 0), "Ag", font=font_cap)[3] + int(6 * scale))
            tag_h = (int(28 * scale) if caption_tag else 0)
            tag_str = caption_tag.upper()
            tw = dr_m.textbbox((0, 0), tag_str, font=font_tag)[2] + int(20 * scale) if caption_tag else 0
            cap_w = max(tw, max((dr_m.textbbox((0, 0), ln, font=font_cap)[2] for ln in lines), default=0)) + int(28 * scale)
            card_h = max(int(34 * scale), tag_h + len(lines) * line_h + int(16 * scale))
            card = PIL_Image.new("RGBA", (max(40, cap_w), card_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(card)
            cy = 0
            if caption_tag:
                tw_inner = dr.textbbox((0, 0), tag_str, font=font_tag)[2]
                dr.rounded_rectangle([0, cy, tw_inner + int(16 * scale), cy + int(22 * scale)], radius=3, fill=(255, 255, 255, 255))
                dr.text((int(8 * scale), cy + int(3 * scale)), tag_str, font=font_tag, fill=(10, 10, 12, 255))
                cy += tag_h + int(4 * scale)
            for line in lines:
                draw_shadowed_text(dr, (0, cy), line, font_cap, (255, 255, 255, 255))
                cy += line_h
            patch_bgr, alpha_mask = pil_to_cv2_patch(card)
            _OVERLAY_CACHE[cache_key] = (patch_bgr, alpha_mask, int(48 * scale), h - patch_bgr.shape[0] - int(34 * scale))
        except Exception:
            pass

    if cache_key in _OVERLAY_CACHE:
        patch_bgr, alpha_mask, ox, oy = _OVERLAY_CACHE[cache_key]
        blend_patch(canvas, patch_bgr, alpha_mask * alpha_fade, ox, oy)


def render_archival_overlays(canvas, sc, prog, sc_dur, t_sec=0.0):
    t_rel = prog * sc_dur
    header, sub_header = sc.get("header", ""), sc.get("sub_header", "")
    if not header and (sc.get("year") or sc.get("venue")) and sc.get("type") not in (
        SceneType.TYPEWRITER_CARD, SceneType.NEWSPAPER_ARTICLE
    ):
        header = " - ".join([str(x).strip() for x in (sc.get("year", ""), sc.get("venue", "")) if x])
    if header or sub_header:
        render_title_header(canvas, header, sub_header, t_rel=t_rel, sc_dur=sc_dur)
    if sc.get("caption") or sc.get("caption_tag"):
        render_photo_caption(canvas, sc.get("caption", ""), sc.get("caption_tag", ""), t_rel=t_rel, sc_dur=sc_dur)
