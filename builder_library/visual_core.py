"""
Core visual primitives: palette, canonical SceneType / TransitionType enums,
easing math, backdrop grading, vignette, diffused drop shadows, Ken Burns
compositors, and panel sequence rendering.
"""

import math

import cv2
import numpy as np

try:
    from PIL import Image as PIL_Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_Image = None
    ImageDraw = None
    ImageFont = None
    PIL_AVAILABLE = False

COLOR_WHITE = (255, 255, 255)
COLOR_OFFWHITE = (244, 244, 245)
COLOR_SILVER = (212, 212, 216)
COLOR_MUTED_SILVER = (161, 161, 170)
COLOR_OBSIDIAN = (9, 7, 7)        # BGR for OpenCV
COLOR_CARBON = (20, 17, 17)       # BGR for OpenCV
COLOR_HAIRLINE = (255, 255, 255)

REF_WIDTH = 1920.0
REF_HEIGHT = 1080.0
PILLARBOX_ASPECT_THRESHOLD = 1.62


class SceneType:
    RAPID_MONTAGE = "rapid_montage"
    VIDEO_MONTAGE = "video_montage"
    HERO_KEN_BURNS = "hero_ken_burns"
    SPLIT = "split"
    QUOTE_CARD = "quote_card"
    TYPEWRITER_CARD = "typewriter_card"
    SPOTLIGHT = "spotlight"
    TRIPTYCH = "triptych"
    QUAD_GRID = "quad_grid"
    VIDEO_BROADCAST = "video_broadcast"
    NEWSPAPER_ARTICLE = "newspaper_article"
    VERTICAL_SCROLL = "vertical_scroll"
    TIMELINE = "timeline"
    EVIDENCE_BOARD = "evidence_board"
    STAT_COUNTER = "stat_counter"
    SOCIAL_POST = "social_post"
    POLAROID_RAIN = "polaroid_rain"
    REDACTED_DOC = "redacted_doc"
    VERSUS_SPLIT = "versus_split"

    VIDEO_TYPES = frozenset({VIDEO_BROADCAST, VIDEO_MONTAGE})
    QUICK_CARD_TYPES = frozenset({TYPEWRITER_CARD, QUOTE_CARD, RAPID_MONTAGE, POLAROID_RAIN})
    IMAGE_SEQUENCE_TYPES = frozenset({
        HERO_KEN_BURNS, QUOTE_CARD, TYPEWRITER_CARD, RAPID_MONTAGE,
        SPOTLIGHT, TRIPTYCH, NEWSPAPER_ARTICLE, VERTICAL_SCROLL,
        STAT_COUNTER, SOCIAL_POST, POLAROID_RAIN, REDACTED_DOC,
    })


class TransitionType:
    CROSSFADE = "crossfade"
    FLASH = "flash"
    DIP_BLACK = "dip_black"
    FADE_BLACK = "fade_black"
    DIP_WHITE = "dip_white"
    FADE_WHITE = "fade_white"
    WIPE_LEFT = "wipe_left"
    WIPE_RIGHT = "wipe_right"
    DIAGONAL_WIPE = "diagonal_wipe"
    BARN_DOORS = "barn_doors"
    WHIP_LEFT = "whip_left"
    WHIP_RIGHT = "whip_right"
    WHIP_UP = "whip_up"
    WHIP_DOWN = "whip_down"
    PUSH_LEFT = "push_left"
    PUSH_RIGHT = "push_right"
    SLIDE_UP = "slide_up"
    SLIDE_DOWN = "slide_down"
    ZOOM_PUNCH = "zoom_punch"
    ZOOM_OUT_PUNCH = "zoom_out_punch"
    ZOOM_BLACKOUT = "zoom_blackout"
    FILM_BURN = "film_burn"
    IRIS_WIPE = "iris_wipe"
    SHUTTER_CUT = "shutter_cut"
    RGB_GLITCH = "rgb_glitch"
    CUT = "cut"

    FAST_TYPES = frozenset({
        FLASH, SHUTTER_CUT, RGB_GLITCH, WHIP_LEFT, WHIP_RIGHT,
        WHIP_UP, WHIP_DOWN, ZOOM_PUNCH, ZOOM_OUT_PUNCH,
    })


_BACKDROP_LUT = np.array([
    np.clip(int(255.0 * math.pow(i / 255.0, 1.45) * 0.72), 0, 255)
    for i in range(256)
], dtype=np.uint8)

_SHADOW_MULT_CACHE = {}
_VIGNETTE_CACHE = {}
_VIGNETTE_U8_CACHE = {}
_BLURRED_BACKDROP_CACHE = {}


def cache_put(cache, key, value, max_size=512):
    if len(cache) > max_size:
        try:
            cache.pop(next(iter(cache)))
        except Exception:
            cache.clear()
    cache[key] = value


def scale_factor(w, h, min_scale=0.40):
    return max(float(min_scale), min(float(w) / REF_WIDTH, float(h) / REF_HEIGHT))


def ease_cosine(p):
    return float(0.5 * (1.0 - math.cos(math.pi * float(p))))


def ease_out_back(t, s=1.70158):
    t = np.clip(float(t) - 1.0, -1.0, 0.0)
    return float(t * t * ((s + 1.0) * t + s) + 1.0)


def ease_out_cubic(t):
    return float(1.0 - math.pow(1.0 - np.clip(float(t), 0.0, 1.0), 3.0))


def ease_in_out_cubic(t):
    t = float(np.clip(t, 0.0, 1.0))
    return float(4.0 * t * t * t) if t < 0.5 else float(1.0 - math.pow(-2.0 * t + 2.0, 3.0) / 2.0)


def grade_dark_backdrop(frame, desat_ratio=0.82):
    if frame is None:
        return frame
    gray_bgr = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.LUT(cv2.addWeighted(frame, 1.0 - desat_ratio, gray_bgr, desat_ratio, 0), _BACKDROP_LUT)


def prepare_translucent_backdrop(frame, blur_k=(21, 21), desat_ratio=0.25, brightness=0.90):
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    sw, sh = max(64, w // 4), max(36, h // 4)
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)

    if desat_ratio > 0.0:
        gray_bgr = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        small = cv2.addWeighted(small, (1.0 - desat_ratio) * brightness, gray_bgr, desat_ratio * brightness, 0)
    elif brightness < 0.99:
        small = cv2.convertScaleAbs(small, alpha=float(brightness), beta=0)

    blurred = cv2.GaussianBlur(small, (blur_k[0] | 1, blur_k[1] | 1), 0)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def draw_hairline_border(panel, color=COLOR_HAIRLINE, thickness=1, alpha=0.38):
    h, w = panel.shape[:2]
    if thickness == 1:
        cv2.rectangle(panel, (0, 0), (w - 1, h - 1), color, 1, cv2.LINE_AA)
    else:
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (w - 1, h - 1), color, thickness, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, panel, 1.0 - alpha, 0, dst=panel)


def get_vignette_mask(w, h):
    key = (w, h)
    if key not in _VIGNETTE_CACHE:
        x = np.linspace(-1, 1, w, dtype=np.float32)
        y = np.linspace(-1, 1, h, dtype=np.float32)
        X, Y = np.meshgrid(x, y)
        _VIGNETTE_CACHE[key] = np.clip(1.0 - 0.45 * (np.sqrt(X**2 + Y**2) ** 1.8), 0.25, 1.0)[:, :, None].astype(np.float32)
    return _VIGNETTE_CACHE[key]


def get_vignette_mask_u8(w, h):
    key = (w, h)
    cached = _VIGNETTE_U8_CACHE.get(key)
    if cached is None:
        u8_1ch = np.clip(get_vignette_mask(w, h) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        cached = cv2.merge([u8_1ch, u8_1ch, u8_1ch])
        _VIGNETTE_U8_CACHE[key] = cached
    return cached


def apply_vignette(canvas):
    h, w = canvas.shape[:2]
    cv2.multiply(canvas, get_vignette_mask_u8(w, h), dst=canvas, scale=1.0 / 255.0)


def pil_to_cv2_patch(pil_image):
    arr = np.array(pil_image)
    return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR), (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]


def blend_patch(canvas, patch_bgr, alpha_mask, x, y):
    ph, pw = patch_bgr.shape[:2]
    ch, cw = canvas.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(cw, x + pw), min(ch, y + ph)
    if x1 >= x2 or y1 >= y2:
        return
    ox1, oy1 = x1 - x, y1 - y
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)
    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    a = alpha_mask[oy1:oy2, ox1:ox2].astype(np.float32)
    p = patch_bgr[oy1:oy2, ox1:ox2].astype(np.float32)
    canvas[y1:y2, x1:x2] = (roi + (p - roi) * a).astype(np.uint8)


def _get_cached_shadow_mult(pw, ph, blur_radius, opacity):
    pw_q, ph_q = max(8, int(round(pw / 8.0) * 8)), max(8, int(round(ph / 8.0) * 8))
    key = (pw_q, ph_q, blur_radius, round(float(opacity), 2))
    cached = _SHADOW_MULT_CACHE.get(key)
    if cached is None:
        pad = blur_radius
        patch_w, patch_h, ds = pw_q + 2 * pad, ph_q + 2 * pad, 4
        sw, sh = max(8, patch_w // ds), max(8, patch_h // ds)
        mask_small = np.zeros((sh, sw), dtype=np.float32)
        rx1, ry1 = max(0, pad // ds), max(0, pad // ds)
        rx2, ry2 = min(sw, (pad + pw_q) // ds), min(sh, (pad + ph_q) // ds)
        if rx2 > rx1 and ry2 > ry1:
            mask_small[ry1:ry2, rx1:rx2] = float(opacity)
        k_small = max(3, (blur_radius // ds) | 1)
        blurred = cv2.resize(cv2.GaussianBlur(mask_small, (k_small, k_small), 0), (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
        mult_1ch = np.clip((1.0 - blurred) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        cached = cv2.merge([mult_1ch, mult_1ch, mult_1ch])
        cache_put(_SHADOW_MULT_CACHE, key, cached, max_size=512)
    return cached, pw_q, ph_q


def apply_drop_shadow(canvas, x, y, pw, ph, blur_radius=35, opacity=0.72, offset_y=14, offset_x=4):
    if pw <= 0 or ph <= 0:
        return
    ch, cw = canvas.shape[:2]
    pad = blur_radius
    sx1, sy1 = x + offset_x - pad, y + offset_y - pad
    x1, y1, x2, y2 = max(0, sx1), max(0, sy1), min(cw, x + offset_x + pw + pad), min(ch, y + offset_y + ph + pad)
    if x2 <= x1 or y2 <= y1:
        return
    cached_mult, pw_q, ph_q = _get_cached_shadow_mult(pw, ph, blur_radius, opacity)
    mult_patch = cached_mult if (pw == pw_q and ph == ph_q) else cv2.resize(cached_mult, (pw + 2 * pad, ph + 2 * pad), interpolation=cv2.INTER_LINEAR)
    ox1, oy1 = x1 - sx1, y1 - sy1
    cv2.multiply(canvas[y1:y2, x1:x2], mult_patch[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)], dst=canvas[y1:y2, x1:x2], scale=1.0 / 255.0)


def blit_panel_clipped(canvas, panel, x, y, draw_shadow=True, blur_radius=30, opacity=0.68, offset_y=12):
    ch, cw = canvas.shape[:2]
    ph, pw = panel.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(cw, x + pw), min(ch, y + ph)
    if x1 >= x2 or y1 >= y2:
        return
    if draw_shadow:
        apply_drop_shadow(canvas, x, y, pw, ph, blur_radius=blur_radius, opacity=opacity, offset_y=offset_y)
    ox1, oy1 = x1 - x, y1 - y
    canvas[y1:y2, x1:x2] = panel[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)]


def generate_procedural_stage_motion(w, h, t_sec, seed=0):
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = COLOR_OBSIDIAN
    t = float(t_sec) + float(seed) * 1.5
    sw, sh = max(64, w // 4), max(36, h // 4)
    scale_x = sw / float(w)
    beam_acc = np.zeros((sh, sw), dtype=np.float32)

    for i in range(3):
        beam_x = (w * 0.5 + math.sin(t * 0.8 + i * 2.0) * (w * 0.35)) * scale_x
        top_x = (w * (0.3 + 0.2 * i)) * scale_x
        w_bot = 140.0 * scale_x
        pts = np.array([[int(top_x), 0], [int(max(0, beam_x - w_bot)), sh], [int(min(sw, beam_x + w_bot)), sh]], np.int32)
        poly_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [pts], 255)
        beam_acc += poly_mask.astype(np.float32) * ((35.0 + 15.0 * math.sin(t + i)) / 255.0)

    beams_full = cv2.resize(np.clip(cv2.GaussianBlur(beam_acc, (11, 11), 0) * 255.0, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    canvas = cv2.add(canvas, cv2.merge([beams_full, beams_full, beams_full]))

    for j in range(12):
        bx, by = int((j * 173.2 + t * 25.0) % w), int((j * 231.4 - t * 18.0) % h)
        bright = int(110 + 50 * math.sin(t * 2.0 + j))
        cv2.circle(canvas, (bx, by), int(4 + (j % 4) * 3), (bright, bright, bright), -1)
    return canvas


def create_blurred_backdrop(img, target_w, target_h, dim=0.85, blur_k=(25, 25)):
    cache_key = (id(img), img.shape[:2], target_w, target_h, round(dim, 2))
    cached = _BLURRED_BACKDROP_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()
    ih, iw = img.shape[:2]
    sw, sh = min(320, target_w), min(180, target_h)
    s_bg = max(sw / float(iw), sh / float(ih))
    M = np.array([[s_bg, 0.0, sw * 0.5 - s_bg * iw * 0.5], [0.0, s_bg, sh * 0.5 - s_bg * ih * 0.5]], dtype=np.float32)
    bg_soft = prepare_translucent_backdrop(cv2.warpAffine(img, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), blur_k=blur_k, desat_ratio=0.25, brightness=dim)
    result = cv2.resize(bg_soft, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    cache_put(_BLURRED_BACKDROP_CACHE, cache_key, result, max_size=32)
    return result.copy()


def get_scene_ambient(asset_catalog, w, h, sc, t_rel):
    return asset_catalog.get_ambient_video_frame(w, h, t_rel, preferred_id=sc.get("backdrop_video_id"), scene_seed=sc.get("scene_seed", 0))


def init_ambient_canvas(canvas, asset_catalog, sc, t_rel, factor=1.0):
    w, h = canvas.shape[1], canvas.shape[0]
    ambient = get_scene_ambient(asset_catalog, w, h, sc, t_rel)
    if factor >= 0.99:
        canvas[:] = ambient
    else:
        cv2.convertScaleAbs(ambient, dst=canvas, alpha=float(factor), beta=0)
    return ambient


def fit_image(img, target_w, target_h, mode="cover"):
    assert img is not None and img.shape[0] > 0 and img.shape[1] > 0, "fit_image received invalid image"
    ih, iw = img.shape[:2]
    if mode == "cover":
        scale = max(target_w / float(iw), target_h / float(ih))
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=(cv2.INTER_AREA if scale < 0.85 else cv2.INTER_LINEAR))
        xo = min(max(0, (nw - target_w) // 2), max(0, nw - target_w))
        if (iw / float(ih)) < (target_w / float(max(1, target_h))) and nh > target_h:
            yo = int(round(np.clip(nh * 0.333 - target_h * 0.5, 0, max(0, nh - target_h))))
        else:
            yo = min(max(0, (nh - target_h) // 2), max(0, nh - target_h))
        cropped = resized[yo:yo + target_h, xo:xo + target_w]
        return cropped if (cropped.shape[0] == target_h and cropped.shape[1] == target_w) else cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    scale = min(target_w / float(iw), target_h / float(ih))
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=(cv2.INTER_AREA if scale < 0.85 else cv2.INTER_LINEAR))
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[:] = COLOR_OBSIDIAN
    canvas[(target_h - nh) // 2:(target_h - nh) // 2 + nh, (target_w - nw) // 2:(target_w - nw) // 2 + nw] = resized
    return canvas


def ken_burns(img, target_w, target_h, t, zoom_start=1.0, zoom_end=1.05, pan_vec=(0.012, 0.008),
              bg_frame=None, rot_deg=0.0, fill_panel=False):
    assert img is not None and img.shape[0] > 0 and img.shape[1] > 0, "ken_burns received invalid image"
    ih, iw = img.shape[:2]
    src_ar, dst_ar = iw / float(ih), target_w / float(max(1, target_h))
    t_clamped = np.clip(float(t), 0.0, 1.0)
    eased_t = t_clamped * t_clamped * (3.0 - 2.0 * t_clamped)
    s = float(max(target_w / float(iw), target_h / float(ih)) * (zoom_start + (zoom_end - zoom_start) * eased_t))
    vis_w, vis_h = target_w / s, target_h / s
    max_pan_x, max_pan_y = max(0.0, (iw - vis_w) * 0.5), max(0.0, (ih - vis_h) * 0.5)
    src_cx = float(np.clip(iw * 0.5 + pan_vec[0] * (eased_t - 0.5) * 2.0 * max_pan_x, vis_w * 0.5, max(vis_w * 0.5, iw - vis_w * 0.5)))
    base_cy = float(np.clip(ih * 0.333, vis_h * 0.5, max(vis_h * 0.5, ih - vis_h * 0.5))) if (src_ar < dst_ar and ih > vis_h) else (ih * 0.5)
    src_cy = float(np.clip(base_cy + pan_vec[1] * (eased_t - 0.5) * 2.0 * max_pan_y, vis_h * 0.5, max(vis_h * 0.5, ih - vis_h * 0.5)))
    M = np.array([[s, 0.0, target_w * 0.5 - s * src_cx], [0.0, s, target_h * 0.5 - s * src_cy]], dtype=np.float32)
    panel = cv2.warpAffine(img, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if fill_panel:
        draw_hairline_border(panel, color=COLOR_HAIRLINE, thickness=1, alpha=0.30)
    return panel


def render_panel_sequence(asset_catalog, refs, target_w, target_h, t_rel, total_dur,
                          zoom_range=(1.0, 1.05), pan_base=(0.012, 0.008), ambient_frame=None,
                          rot_deg=0.0, fill_panel=False):
    if not isinstance(refs, (list, tuple)):
        refs = [refs]
    n, z_start, z_end = len(refs), zoom_range[0], zoom_range[1]
    if n == 1:
        return ken_burns(asset_catalog.load_image(refs[0]), target_w, target_h, t_rel / max(1e-5, total_dur), zoom_start=z_start, zoom_end=z_end, pan_vec=pan_base, fill_panel=fill_panel)

    slot_dur = total_dur / float(n)
    fade_dur = min(0.65, slot_dur * 0.35)
    slot_idx = min(n - 1, int(t_rel / slot_dur))
    t_start_k = 0.0 if slot_idx == 0 else (slot_idx * slot_dur - fade_dur)
    t_end_k = (slot_idx + 1) * slot_dur if slot_idx < n - 1 else total_dur
    cur_prog = (t_rel - t_start_k) / max(1e-5, t_end_k - t_start_k)
    dir_flip = -1.0 if (slot_idx % 2 == 1) else 1.0
    cur_panel = ken_burns(asset_catalog.load_image(refs[slot_idx]), target_w, target_h, cur_prog, zoom_start=z_start, zoom_end=z_end, pan_vec=(pan_base[0] * dir_flip, pan_base[1] * dir_flip), fill_panel=fill_panel)

    time_left = (slot_idx + 1) * slot_dur - t_rel
    if slot_idx < n - 1 and time_left < fade_dur:
        alpha = ease_cosine((fade_dur - time_left) / max(1e-5, fade_dur))
        next_idx = slot_idx + 1
        t_start_n = next_idx * slot_dur - fade_dur
        t_end_n = (next_idx + 1) * slot_dur if next_idx < n - 1 else total_dur
        next_panel = ken_burns(asset_catalog.load_image(refs[next_idx]), target_w, target_h, (t_rel - t_start_n) / max(1e-5, t_end_n - t_start_n), zoom_start=z_start, zoom_end=z_end, pan_vec=(pan_base[0] * (-dir_flip), pan_base[1] * (-dir_flip)), fill_panel=fill_panel)
        return cv2.addWeighted(cur_panel, 1.0 - alpha, next_panel, alpha, 0)
    return cur_panel
