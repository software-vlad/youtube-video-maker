"""
High-impact reusable documentary components used across 50-90% of video essays:
  1. vertical_scroll : 1x, 2x, or 3x column image reel scrolling smoothly down/up
  2. timeline        : animated chronological milestone rail & popping photo cards
  3. evidence_board  : dark investigative pinboard with tilted Polaroids & strings
  4. stat_counter    : animated big-number odometer & comparison progress bars
  5. social_post     : dark/light X/social post card with yellow highlight sweep
"""

import math

import cv2
import numpy as np

from .newspaper import (
    _fit_single_line_font,
    _pick_first_image,
    _select_best_body_font,
    apply_yellow_highlighter_sweep,
    layout_paragraph_tokens,
    tokenize_with_highlights,
)
from .typography import get_modern_font, wrap_text_lines
from .visual_core import (
    COLOR_HAIRLINE,
    COLOR_OBSIDIAN,
    COLOR_SILVER,
    COLOR_WHITE,
    PIL_AVAILABLE,
    PIL_Image,
    ImageDraw,
    apply_drop_shadow,
    blit_panel_clipped,
    cache_put,
    draw_hairline_border,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
    fit_image,
    init_ambient_canvas,
    scale_factor,
)

_SCROLL_STRIP_CACHE = {}
_BOARD_CACHE = {}
_SOCIAL_CACHE = {}


def _normalize_image_list(sc):
    refs = sc.get("images") if sc.get("images") is not None else sc.get("image")
    if refs is None:
        return [0]
    if isinstance(refs, (list, tuple)):
        out = [r[0] if isinstance(r, (list, tuple)) and r else r for r in refs]
        return out if out else [0]
    return [refs]


def _build_scroll_strip(asset_catalog, img_refs, cols, strip_w, card_h, gap_x, gap_y):
    rows = (len(img_refs) + cols - 1) // cols
    cell_w = max(40, (strip_w - (cols - 1) * gap_x) // cols)
    total_h = max(card_h + gap_y, rows * (card_h + gap_y))

    strip_bgr = np.zeros((total_h, strip_w, 3), dtype=np.uint8)
    strip_mask = np.zeros((total_h, strip_w), dtype=np.uint8)

    for idx, ref in enumerate(img_refs):
        r, c = divmod(idx, cols)
        items_in_row = cols if r < rows - 1 else (len(img_refs) - r * cols)
        row_total_w = items_in_row * cell_w + max(0, items_in_row - 1) * gap_x
        row_start_x = (strip_w - row_total_w) // 2
        px = row_start_x + c * (cell_w + gap_x)
        py = r * (card_h + gap_y)

        photo = asset_catalog.load_image(ref)
        fitted = fit_image(photo, cell_w, card_h, mode="cover")
        draw_hairline_border(fitted, color=COLOR_HAIRLINE, thickness=1, alpha=0.45)

        strip_bgr[py:py + card_h, px:px + cell_w] = fitted
        strip_mask[py:py + card_h, px:px + cell_w] = 255

    return strip_bgr, strip_mask


def render_vertical_scroll_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    img_refs = _normalize_image_list(sc)
    cols = max(1, min(3, int(sc.get("columns", 2))))
    direction = str(sc.get("direction", "down")).strip().lower()
    speed_mult = float(sc.get("scroll_speed", 1.0))

    s = scale_factor(w, h, min_scale=0.42)
    width_frac = {1: 0.56, 2: 0.78, 3: 0.88}[cols]
    strip_w = int(w * width_frac)
    gap_x = max(10, int(18 * s))
    gap_y = max(12, int(22 * s))
    card_h = {1: int(h * 0.48), 2: int(h * 0.38), 3: int(h * 0.30)}[cols]

    min_items = cols * max(3, int(math.ceil((h * 1.45) / float(max(1, card_h + gap_y)))))
    while len(img_refs) < min_items:
        img_refs = img_refs + img_refs

    cache_key = ("vscroll_v2", w, h, cols, strip_w, card_h, tuple(str(r) for r in img_refs))
    cached = _SCROLL_STRIP_CACHE.get(cache_key)
    if cached is None:
        cached = _build_scroll_strip(asset_catalog, img_refs, cols, strip_w, card_h, gap_x, gap_y)
        cache_put(_SCROLL_STRIP_CACHE, cache_key, cached, max_size=24)

    strip_bgr, strip_mask = cached
    total_h = strip_bgr.shape[0]
    max_travel = max(int(h * 0.45), total_h - int(h * 0.78))
    steady_travel = min(float(max_travel), max(float(h * 0.35), sc_dur * 135.0 * s * speed_mult))

    if direction == "up":
        src_y = prog * steady_travel
    else:
        src_y = (1.0 - prog) * steady_travel

    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -float(src_y)]], dtype=np.float32)
    view_bgr = cv2.warpAffine(strip_bgr, M, (strip_w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    view_mask = cv2.warpAffine(strip_mask, M, (strip_w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)

    edge_h = max(24, int(70 * s))
    alpha_f = (view_mask.astype(np.float32) / 255.0)
    alpha_f[:edge_h, :] *= np.linspace(0.0, 1.0, edge_h, dtype=np.float32)[:, None]
    alpha_f[-edge_h:, :] *= np.linspace(1.0, 0.0, edge_h, dtype=np.float32)[:, None]

    ox = (w - strip_w) // 2
    roi = canvas[:, ox:ox + strip_w].astype(np.float32)
    a3 = alpha_f[:, :, None]
    canvas[:, ox:ox + strip_w] = (roi * (1.0 - a3) + view_bgr.astype(np.float32) * a3).astype(np.uint8)


def render_timeline_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    milestones = list(sc.get("milestones", []))[:5]
    if not milestones:
        return
    n = len(milestones)
    s = scale_factor(w, h, min_scale=0.42)

    rail_y = int(h * 0.70)
    left_x, right_x = int(w * 0.12), int(w * 0.88)
    span_w = max(1, right_x - left_x)
    xs = [left_x + (int(span_w * i / max(1, n - 1)) if n > 1 else span_w // 2) for i in range(n)]

    fill_p = ease_in_out_cubic(min(1.0, t_rel / max(0.8, sc_dur * 0.72)))
    active_idx = sc.get("active_index", min(n - 1, int(fill_p * n)))

    cv2.line(canvas, (left_x, rail_y), (right_x, rail_y), (85, 85, 95), max(2, int(4 * s)), cv2.LINE_AA)
    fill_x = left_x + int(span_w * fill_p)
    cv2.line(canvas, (left_x, rail_y), (fill_x, rail_y), COLOR_WHITE, max(3, int(6 * s)), cv2.LINE_AA)

    card_w = min(int(w * 0.19), int(span_w / max(1, n) * 0.88))
    card_h = int(card_w * 0.68)

    font_yr = get_modern_font(size=max(16, int(30 * s)), bold=True, display=True)
    font_lbl = get_modern_font(size=max(10, int(15 * s)), bold=True)

    for i, m in enumerate(milestones):
        nx = xs[i]
        reached = nx <= fill_x + 4
        node_r = max(6, int((13 if i == active_idx else 9) * s))
        cv2.circle(canvas, (nx, rail_y), node_r, COLOR_WHITE if reached else (70, 70, 78), -1, cv2.LINE_AA)
        cv2.circle(canvas, (nx, rail_y), node_r + 3, COLOR_SILVER if i == active_idx else (45, 45, 50), 2, cv2.LINE_AA)

        reveal_t = (i / float(max(1, n))) * (sc_dur * 0.55)
        pop = ease_out_back(min(1.0, max(0.0, t_rel - reveal_t) / 0.55))
        if pop > 0.02 and m.get("image") is not None:
            cw_i = max(10, int(card_w * (0.85 + 0.15 * pop)))
            ch_i = max(10, int(card_h * (0.85 + 0.15 * pop)))
            photo = fit_image(asset_catalog.load_image(m["image"]), cw_i, ch_i, mode="cover")
            draw_hairline_border(photo, color=(COLOR_WHITE if i == active_idx else COLOR_SILVER), thickness=(2 if i == active_idx else 1), alpha=0.85)
            cy = rail_y - ch_i - int(36 * s) - int((1.0 - pop) * 50 * s)
            cv2.line(canvas, (nx, rail_y - node_r), (nx, cy + ch_i), COLOR_SILVER, 1, cv2.LINE_AA)
            blit_panel_clipped(canvas, photo, nx - cw_i // 2, cy, blur_radius=24, opacity=0.72, offset_y=10)

        if PIL_AVAILABLE and font_yr:
            yr_txt = str(m.get("year", "")).upper()
            lbl_txt = str(m.get("label", "")).upper()
            badge_w = max(card_w, int(200 * s))
            lbl_lh = max(16, int(20 * s))
            badge_h = int(44 * s) + lbl_lh * 2
            pil_b = PIL_Image.new("RGBA", (badge_w, badge_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(pil_b)
            yw = dr.textbbox((0, 0), yr_txt, font=font_yr)[2]
            dr.text(((badge_w - yw) // 2, 0), yr_txt, font=font_yr, fill=(255, 255, 255, 255 if reached else 140))
            for l_i, line in enumerate(wrap_text_lines(dr, lbl_txt, font_lbl, badge_w - 8, max_lines=2)):
                lw = dr.textbbox((0, 0), line, font=font_lbl)[2]
                dr.text(((badge_w - lw) // 2, int(36 * s) + l_i * lbl_lh), line, font=font_lbl, fill=(212, 212, 216, 235 if reached else 110))
            arr = np.array(pil_b)
            pbgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            am = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
            bx = max(0, min(w - badge_w, nx - badge_w // 2))
            by = min(h - badge_h - 4, rail_y + int(22 * s))
            roi = canvas[by:by + badge_h, bx:bx + badge_w].astype(np.float32)
            canvas[by:by + badge_h, bx:bx + badge_w] = (roi + (pbgr.astype(np.float32) - roi) * am).astype(np.uint8)


def _build_evidence_board(w, h, items, asset_catalog):
    s = scale_factor(w, h, min_scale=0.42)
    n = min(5, len(items))
    layouts = {
        1: [(0.50, 0.50, -2.0)],
        2: [(0.30, 0.48, -3.0), (0.70, 0.50, 2.8)],
        3: [(0.23, 0.46, -3.5), (0.50, 0.54, 1.8), (0.77, 0.46, 3.2)],
        4: [(0.24, 0.36, -3.2), (0.74, 0.34, 2.8), (0.28, 0.70, 2.4), (0.72, 0.70, -2.5)],
        5: [(0.20, 0.34, -3.5), (0.50, 0.32, 1.5), (0.80, 0.35, 3.0), (0.34, 0.71, 2.4), (0.68, 0.71, -2.6)],
    }
    coords = layouts.get(n, layouts[4])
    pol_w = int(w * (0.28 if n == 1 else (0.26 if n <= 3 else 0.22)))
    img_w = pol_w - int(22 * s)
    img_h = int(img_w * 0.72)
    pol_h = img_h + int(62 * s)

    pins = []
    cards = []
    for i in range(n):
        it = items[i]
        cx_f, cy_f, angle = coords[i]
        cx, cy = int(w * cx_f), int(h * cy_f)

        pol = np.full((pol_h, pol_w, 4), (242, 240, 236, 255), dtype=np.uint8)
        photo = fit_image(asset_catalog.load_image(it["image"]), img_w, img_h, mode="cover")
        px_off, py_off = (pol_w - img_w) // 2, int(12 * s)
        pol[py_off:py_off + img_h, px_off:px_off + img_w, :3] = photo
        cv2.rectangle(pol, (0, 0), (pol_w - 1, pol_h - 1), (185, 182, 176, 255), 1)

        lbl = str(it.get("label", "")).upper()
        if PIL_AVAILABLE and lbl:
            pil_p = PIL_Image.fromarray(cv2.cvtColor(pol, cv2.COLOR_BGRA2RGBA))
            dr = ImageDraw.Draw(pil_p)
            font_lbl, l_bb = _fit_single_line_font(dr, lbl, None, img_w, max(11, int(16 * s)), min_px=9, bold=True)
            lw = l_bb[2] - l_bb[0]
            dr.text((max(6, (pol_w - lw) // 2 - l_bb[0]), py_off + img_h + int(14 * s)), lbl, font=font_lbl, fill=(24, 24, 28, 255))
            pol = cv2.cvtColor(np.array(pil_p), cv2.COLOR_RGBA2BGRA)

        diag = int(math.ceil(math.hypot(pol_w, pol_h))) + 6
        M = cv2.getRotationMatrix2D((pol_w / 2.0, pol_h / 2.0), angle, 1.0)
        M[0, 2] += (diag - pol_w) * 0.5
        M[1, 2] += (diag - pol_h) * 0.5
        rot_rgba = cv2.warpAffine(
            pol, M, (diag, diag),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )

        rad_a = math.radians(-angle)
        rel_x, rel_y = 0.0, -pol_h / 2.0 + int(10 * s)
        pin_x = int(round(cx + rel_x * math.cos(rad_a) - rel_y * math.sin(rad_a)))
        pin_y = int(round(cy + rel_x * math.sin(rad_a) + rel_y * math.cos(rad_a)))
        pins.append((pin_x, pin_y, it.get("pin_color", "red")))
        cards.append((cx - diag // 2, cy - diag // 2, rot_rgba))

    return cards, pins


def _blit_rotated_rgba(canvas, rot_rgba, px, py, s):
    ch, cw = canvas.shape[:2]
    dh, dw = rot_rgba.shape[:2]
    sh_ox, sh_oy = int(6 * s), int(12 * s)

    a_full = rot_rgba[:, :, 3]
    sh_small = cv2.resize(a_full, (max(8, dw // 4), max(8, dh // 4)), interpolation=cv2.INTER_AREA)
    sh_blur = cv2.resize(cv2.GaussianBlur(sh_small, (7, 7), 0), (dw, dh), interpolation=cv2.INTER_LINEAR)

    sx1, sy1 = max(0, px + sh_ox), max(0, py + sh_oy)
    sx2, sy2 = min(cw, px + sh_ox + dw), min(ch, py + sh_oy + dh)
    if sx2 > sx1 and sy2 > sy1:
        sox1, soy1 = sx1 - (px + sh_ox), sy1 - (py + sh_oy)
        dark = 1.0 - (sh_blur[soy1:soy1 + (sy2 - sy1), sox1:sox1 + (sx2 - sx1)].astype(np.float32) / 255.0) * 0.62
        canvas[sy1:sy2, sx1:sx2] = (canvas[sy1:sy2, sx1:sx2].astype(np.float32) * dark[:, :, None]).astype(np.uint8)

    x1, y1, x2, y2 = max(0, px), max(0, py), min(cw, px + dw), min(ch, py + dh)
    if x2 > x1 and y2 > y1:
        ox1, oy1 = x1 - px, y1 - py
        crop = rot_rgba[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)]
        alpha = (crop[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        roi = canvas[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = (roi * (1.0 - alpha) + crop[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)


def render_evidence_board_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel, factor=0.55)

    items = list(sc.get("items") or [])
    if not items and sc.get("images") is not None:
        labels = sc.get("labels", [])
        imgs = sc["images"] if isinstance(sc["images"], (list, tuple)) else [sc["images"]]
        items = [{"image": ref, "label": (labels[i] if i < len(labels) else "")} for i, ref in enumerate(imgs)]
    if not items:
        return

    cache_key = ("evboard_v2", w, h, tuple((str(it.get("image")), str(it.get("label", ""))) for it in items[:5]))
    cached = _BOARD_CACHE.get(cache_key)
    if cached is None:
        cached = _build_evidence_board(w, h, items, asset_catalog)
        cache_put(_BOARD_CACHE, cache_key, cached, max_size=32)

    cards, pins = cached
    s = scale_factor(w, h, min_scale=0.42)

    for i, (px, py, rot_rgba) in enumerate(cards):
        pop = ease_out_back(min(1.0, max(0.0, t_rel - i * 0.22) / 0.55))
        if pop <= 0.02:
            continue
        cur_y = py + int((1.0 - pop) * 90 * s)
        _blit_rotated_rgba(canvas, rot_rgba, px, cur_y, s)

    for i in range(len(pins) - 1):
        str_p = ease_out_cubic(min(1.0, max(0.0, t_rel - (0.55 + i * 0.30)) / 0.55))
        if str_p <= 0.01:
            continue
        x0, y0, _ = pins[i]
        x1, y1, _ = pins[i + 1]
        ex, ey = int(x0 + (x1 - x0) * str_p), int(y0 + (y1 - y0) * str_p)
        cv2.line(canvas, (x0, y0), (ex, ey), (36, 36, 210), max(2, int(3 * s)), cv2.LINE_AA)

    for i, (px, py, pcol) in enumerate(pins):
        if t_rel >= i * 0.22 + 0.15:
            bgr = (40, 40, 220) if pcol == "red" else COLOR_SILVER
            cv2.circle(canvas, (px, py), max(5, int(8 * s)), bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), max(5, int(8 * s)), COLOR_WHITE, 1, cv2.LINE_AA)


def _parse_stat_float(val):
    if isinstance(val, (int, float, np.number)):
        return float(val), isinstance(val, float) and not float(val).is_integer()
    cleaned = "".join(ch for ch in str(val or "0") if ch.isdigit() or ch in ".-")
    try:
        f = float(cleaned)
        return f, "." in cleaned and not f.is_integer()
    except ValueError:
        return 0.0, False


def render_stat_counter_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 5.2)
    t_rel = prog * sc_dur

    img_ref = _pick_first_image(sc)
    if img_ref is not None:
        bg_img = fit_image(asset_catalog.load_image(img_ref), w, h, mode="cover")
        ambient = init_ambient_canvas(canvas, asset_catalog, sc, t_rel)
        cv2.convertScaleAbs(cv2.addWeighted(ambient, 0.35, bg_img, 0.65, 0), dst=canvas, alpha=0.45, beta=0)
    else:
        init_ambient_canvas(canvas, asset_catalog, sc, t_rel, factor=0.55)

    stats = list(sc.get("stats") or [])
    if not stats and "value" in sc:
        stats = [{"value": sc["value"], "prefix": sc.get("prefix", ""), "suffix": sc.get("suffix", ""), "label": sc.get("label", "")}]
    if not stats or not PIL_AVAILABLE:
        return

    stats = stats[:3]
    s = scale_factor(w, h, min_scale=0.42)
    count_p = ease_out_cubic(min(1.0, max(0.0, t_rel - 0.10) / max(0.8, sc_dur * 0.55)))

    n = len(stats)
    card_w = min(int(w * 0.78), int(w * (0.58 if n == 1 else (0.40 if n == 2 else 0.28))))
    gap = int(28 * s)
    total_w = n * card_w + (n - 1) * gap
    start_x = (w - total_w) // 2
    card_h = int(h * 0.40)
    cy = (h - card_h) // 2

    max_num_px = max(32, int((92 if n == 1 else 64) * s))
    font_lbl = get_modern_font(size=max(12, int(20 * s)), bold=True)
    max_val = max([abs(_parse_stat_float(st.get("value", 1))[0]) for st in stats] + [1.0])

    for i, st in enumerate(stats):
        cx = start_x + i * (card_w + gap)
        pop = ease_out_back(min(1.0, max(0.0, t_rel - i * 0.14) / 0.55))
        cur_y = cy + int((1.0 - pop) * 70 * s)

        apply_drop_shadow(canvas, cx, cur_y, card_w, card_h, blur_radius=34, opacity=0.75, offset_y=12)
        roi = canvas[max(0, cur_y):min(h, cur_y + card_h), max(0, cx):min(w, cx + card_w)]
        if roi.size > 0:
            roi[:] = np.clip(roi.astype(np.float32) * 0.25 + np.array(COLOR_OBSIDIAN, dtype=np.float32) * 0.75, 0, 255).astype(np.uint8)
        cv2.rectangle(canvas, (cx, cur_y), (cx + card_w, cur_y + card_h), (85, 85, 92), 1, cv2.LINE_AA)

        target_val, is_frac = _parse_stat_float(st.get("value", 0))
        cur_val = target_val * count_p
        val_str = f"{cur_val:,.2f}" if is_frac else f"{int(round(cur_val)):,}"
        full_val_str = f"{target_val:,.2f}" if is_frac else f"{int(round(target_val)):,}"
        prefix = st.get("prefix", "")
        suffix = st.get("suffix", "")
        display_str = f"{prefix}{val_str}{suffix}"
        max_display_str = f"{prefix}{full_val_str}{suffix}"

        pil_c = PIL_Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(pil_c)
        font_num, _ = _fit_single_line_font(dr, max_display_str, "display", max(40, card_w - int(36 * s)), max_num_px, min_px=max(20, int(24 * s)), bold=True)
        nbb = dr.textbbox((0, 0), display_str, font=font_num)
        nw = nbb[2] - nbb[0]
        dr.text(((card_w - nw) // 2 - nbb[0], int(card_h * 0.20)), display_str, font=font_num, fill=(255, 255, 255, 255))

        lbl = str(st.get("label", "")).upper()
        for l_i, line in enumerate(wrap_text_lines(dr, lbl, font_lbl, card_w - int(36 * s), max_lines=2)):
            lw = dr.textbbox((0, 0), line, font=font_lbl)[2]
            dr.text(((card_w - lw) // 2, int(card_h * 0.60) + l_i * int(26 * s)), line, font=font_lbl, fill=(212, 212, 216, 235))

        bar_pad = int(28 * s)
        bar_y = card_h - int(26 * s)
        bar_w = int((card_w - bar_pad * 2) * (abs(target_val) / max_val) * count_p)
        dr.rectangle([bar_pad, bar_y, card_w - bar_pad, bar_y + max(3, int(5 * s))], fill=(55, 55, 62, 200))
        if bar_w > 2:
            dr.rectangle([bar_pad, bar_y, bar_pad + bar_w, bar_y + max(3, int(5 * s))], fill=(255, 255, 255, 255))

        arr = np.array(pil_c)
        pbgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
        am = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        x1, y1, x2, y2 = max(0, cx), max(0, cur_y), min(w, cx + card_w), min(h, cur_y + card_h)
        if x2 > x1 and y2 > y1:
            ox1, oy1 = x1 - cx, y1 - cur_y
            r2 = canvas[y1:y2, x1:x2].astype(np.float32)
            a2 = am[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)]
            p2 = pbgr[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)].astype(np.float32)
            canvas[y1:y2, x1:x2] = (r2 + (p2 - r2) * a2).astype(np.uint8)


def _build_social_card(card_w, card_h, sc, asset_catalog):
    s = scale_factor(card_w, card_h, min_scale=0.45) * 1.15
    dark = str(sc.get("theme", "dark")).lower() == "dark"
    bg_col = (20, 23, 28, 255) if dark else (252, 252, 254, 255)
    ink = (242, 244, 248, 255) if dark else (18, 20, 24, 255)
    muted = (145, 152, 165, 255) if dark else (95, 102, 115, 255)
    border = (62, 68, 78, 255) if dark else (216, 220, 226, 255)

    pil_bg = PIL_Image.new("RGBA", (card_w, card_h), bg_col)
    dr = ImageDraw.Draw(pil_bg)
    pad = max(24, int(44 * s))

    font_auth = get_modern_font(size=max(16, int(24 * s)), bold=True)
    font_hdl = get_modern_font(size=max(12, int(17 * s)), bold=False)
    font_date = get_modern_font(size=max(11, int(16 * s)), bold=False)

    av_size = max(36, int(58 * s))
    av_ref = sc["avatar"] if sc.get("avatar") is not None else _pick_first_image(sc)
    if av_ref is not None:
        try:
            av_fit = fit_image(asset_catalog.load_image(av_ref), av_size, av_size, mode="cover")
            av_pil = PIL_Image.fromarray(cv2.cvtColor(av_fit, cv2.COLOR_BGR2RGB)).convert("RGBA")
            mask_c = PIL_Image.new("L", (av_size, av_size), 0)
            ImageDraw.Draw(mask_c).ellipse([0, 0, av_size - 1, av_size - 1], fill=255)
            pil_bg.paste(av_pil, (pad, pad), mask_c)
        except Exception:
            dr.ellipse([pad, pad, pad + av_size, pad + av_size], fill=(75, 82, 95, 255))
    else:
        dr.ellipse([pad, pad, pad + av_size, pad + av_size], fill=(75, 82, 95, 255))

    tx = pad + av_size + max(12, int(16 * s))
    author = str(sc.get("author", "Archive Account")).strip()
    handle = str(sc.get("handle", "@archive")).strip()
    dr.text((tx, pad + 2), author, font=font_auth, fill=ink)

    aw = dr.textbbox((0, 0), author, font=font_auth)[2]
    bx, by, br = tx + aw + int(10 * s), pad + int(14 * s), max(7, int(10 * s))
    dr.ellipse([bx - br, by - br, bx + br, by + br], fill=(29, 155, 240, 255))
    dr.text((tx, pad + int(30 * s)), handle, font=font_hdl, fill=muted)

    cur_y = pad + av_size + max(18, int(28 * s))
    img_ref = _pick_first_image(sc) if sc.get("show_media", True) else None
    text_w = card_w - pad * 2
    date_pad = int(40 * s)
    max_body_y = card_h - pad - date_pad

    if img_ref is not None:
        pic_h = int(card_h * 0.34)
        max_body_y -= (pic_h + int(20 * s))

    avail_h = max(60, max_body_y - cur_y)
    paragraphs = [p.strip() for p in str(sc.get("text", "")).strip().split("\n") if p.strip()]
    highlights = sc.get("highlights", [])

    font_body, _, body_lh, para_gap, _ = _select_best_body_font(
        dr, paragraphs, highlights, [(text_w, avail_h)], s, "regular",
        min_px=int(13 * s), max_px=int(26 * s), use_dropcap=False,
    )

    all_hl_rects, text_y = [], cur_y
    for para in paragraphs:
        if text_y + body_lh > max_body_y:
            break
        text_y, _, rects = layout_paragraph_tokens(
            dr, tokenize_with_highlights(para, highlights), font_body, text_w, pad, text_y, body_lh, max_body_y, ink
        )
        all_hl_rects.extend(rects)
        text_y += para_gap

    if img_ref is not None:
        pic_h = int(card_h * 0.34)
        pic_y = card_h - pad - date_pad - pic_h
        try:
            fitted = fit_image(asset_catalog.load_image(img_ref), text_w, pic_h, mode="cover")
            pil_bg.paste(PIL_Image.fromarray(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)).convert("RGBA"), (pad, pic_y))
            dr.rectangle([pad, pic_y, pad + text_w - 1, pic_y + pic_h - 1], outline=border, width=1)
        except Exception:
            pass

    date_str = str(sc.get("date", "VERIFIED POST")).upper()
    dr.line([pad, card_h - pad - int(26 * s), card_w - pad, card_h - pad - int(26 * s)], fill=border, width=1)
    dr.text((pad, card_h - pad - int(18 * s)), date_str, font=font_date, fill=muted)
    dr.rectangle([0, 0, card_w - 1, card_h - 1], outline=border, width=2)

    return cv2.cvtColor(np.array(pil_bg.convert("RGB")), cv2.COLOR_RGB2BGR), hl_rects


def render_social_post_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 5.2)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    img_ref = _pick_first_image(sc) if sc.get("show_media", True) else None
    av_ref = sc["avatar"] if sc.get("avatar") is not None else _pick_first_image(sc)

    card_w, card_h = int(w * 0.68), int(h * (0.72 if img_ref is not None else 0.50))
    cache_key = (
        "social_v3", w, h, str(sc.get("theme", "dark")), str(sc.get("author", "")),
        str(sc.get("handle", "")), str(sc.get("date", "")), str(sc.get("text", "")),
        tuple(sc.get("highlights") or ()), str(img_ref), str(av_ref), bool(sc.get("show_media", True))
    )
    cached = _SOCIAL_CACHE.get(cache_key)
    if cached is None and PIL_AVAILABLE:
        cached = _build_social_card(card_w, card_h, sc, asset_catalog)
        cache_put(_SOCIAL_CACHE, cache_key, cached, max_size=32)
    if cached is None:
        return

    base_card, hl_rects = cached
    slide_dur = min(0.75, sc_dur * 0.25)
    slide_p = ease_out_back(t_rel / max(1e-4, slide_dur), s=1.15) if t_rel < slide_dur else 1.0
    hl_prog = ease_in_out_cubic(np.clip((t_rel - slide_dur * 0.80) / max(0.8, min(2.2, (sc_dur - slide_dur) * 0.6)), 0.0, 1.0))

    if str(sc.get("theme", "dark")).lower() == "dark" and hl_rects and hl_prog > 0.001:
        card_lit = base_card.copy()
        widths = [max(1, r[2] - r[0]) for r in hl_rects]
        target_px = float(hl_prog) * sum(widths)
        acc = 0.0
        for (x1, y1, x2, y2), rw in zip(hl_rects, widths):
            if acc >= target_px:
                break
            cx2 = x1 + max(1, int(round(rw * min(1.0, (target_px - acc) / float(rw)))))
            roi = card_lit[max(0, y1):min(card_h, y2), max(0, x1):min(card_w, cx2)]
            if roi.size > 0:
                gold = np.full_like(roi, (30, 175, 225))
                roi[:] = cv2.addWeighted(roi, 0.58, gold, 0.42, 0)
            acc += rw
    else:
        card_lit = apply_yellow_highlighter_sweep(base_card, hl_rects, hl_prog)

    cur_y = int(round((h + 40) + (((h - card_h) // 2) - (h + 40)) * slide_p))
    blit_panel_clipped(canvas, card_lit, (w - card_w) // 2, cur_y, blur_radius=42, opacity=0.76, offset_y=14)
