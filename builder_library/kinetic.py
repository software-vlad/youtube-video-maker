"""
High-energy kinetic documentary components:
  1. polaroid_rain : Real 1/2.5g gravity + air-drag + flutter Polaroid photo cascade
  2. redacted_doc  : Declassified contract/FBI sheet with un-redacting bars & stamp slam
  3. versus_split  : Dramatic left-vs-right rivalry / feud clash screen
"""

import math

import cv2
import numpy as np

from .newspaper import (
    _fit_single_line_font,
    _fit_wrapped_block,
    _pick_first_image,
    _select_best_body_font,
    apply_yellow_highlighter_sweep,
    layout_paragraph_tokens,
    tokenize_with_highlights,
)
from .typography import get_modern_font
from .visual_core import (
    COLOR_SILVER,
    COLOR_WHITE,
    PIL_AVAILABLE,
    PIL_Image,
    ImageDraw,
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

_POLAROID_CARD_CACHE = {}
_POLAROID_TRAJECTORY_CACHE = {}
_REDACTED_CACHE = {}


def _normalize_image_list(sc):
    refs = sc.get("images") if sc.get("images") is not None else sc.get("image")
    if refs is None:
        return [0]
    if isinstance(refs, (list, tuple)):
        out = [r[0] if isinstance(r, (list, tuple)) and r else r for r in refs]
        return out if out else [0]
    return [refs]


def _build_polaroid_rgba(asset_catalog, ref, pw, ph, stamp_txt=""):
    pad = 4
    border_side = max(8, int(pw * 0.065))
    border_top = max(8, int(pw * 0.065))
    img_w = pw - border_side * 2
    img_h = max(20, int(ph * 0.72))

    card = np.full((ph, pw, 4), (238, 241, 245, 255), dtype=np.uint8)
    photo = fit_image(asset_catalog.load_image(ref), img_w, img_h, mode="cover")

    card[border_top:border_top + img_h, border_side:border_side + img_w, :3] = photo
    cv2.rectangle(card, (border_side, border_top), (border_side + img_w - 1, border_top + img_h - 1), (185, 185, 188, 255), 1)
    cv2.rectangle(card, (0, 0), (pw - 1, ph - 1), (175, 173, 168, 255), 1)

    if stamp_txt and PIL_AVAILABLE:
        pil_c = PIL_Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGRA2RGBA))
        dr = ImageDraw.Draw(pil_c)
        font_st, st_bb = _fit_single_line_font(dr, stamp_txt, "editorial", img_w, max(10, int(pw * 0.055)), min_px=9, weight=700)
        tw = st_bb[2] - st_bb[0]
        ty = border_top + img_h + max(6, (ph - (border_top + img_h) - (st_bb[3] - st_bb[1])) // 2 - st_bb[1])
        dr.text((max(border_side, (pw - tw) // 2 - st_bb[0]), ty), stamp_txt, font=font_st, fill=(58, 56, 54, 215))
        card = cv2.cvtColor(np.array(pil_c), cv2.COLOR_RGBA2BGRA)

    padded = np.zeros((ph + pad * 2, pw + pad * 2, 4), dtype=np.uint8)
    padded[pad:pad + ph, pad:pad + pw] = card
    return padded


def _composite_rotated_polaroid(canvas, card_rgba, cx, cy, angle_deg, s):
    ch, cw = canvas.shape[:2]
    oh, ow = card_rgba.shape[:2]
    diag = int(math.ceil(math.hypot(ow, oh))) + 6

    cx_int = int(math.floor(cx))
    cy_int = int(math.floor(cy))
    sub_dx = float(cx - cx_int)
    sub_dy = float(cy - cy_int)

    M = cv2.getRotationMatrix2D((ow / 2.0, oh / 2.0), angle_deg, 1.0)
    M[0, 2] += (diag - ow) * 0.5 + sub_dx
    M[1, 2] += (diag - oh) * 0.5 + sub_dy
    rot = cv2.warpAffine(
        card_rgba, M, (diag, diag),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )

    x0 = cx_int - diag // 2
    y0 = cy_int - diag // 2
    sh_ox, sh_oy = int(12 * s), int(16 * s)

    a_full = rot[:, :, 3]
    sh_small = cv2.resize(a_full, (max(8, diag // 4), max(8, diag // 4)), interpolation=cv2.INTER_AREA)
    sh_blur = cv2.resize(cv2.GaussianBlur(sh_small, (7, 7), 0), (diag, diag), interpolation=cv2.INTER_LINEAR)

    sx1, sy1 = max(0, x0 + sh_ox), max(0, y0 + sh_oy)
    sx2, sy2 = min(cw, x0 + sh_ox + diag), min(ch, y0 + sh_oy + diag)
    if sx2 > sx1 and sy2 > sy1:
        sox1, soy1 = sx1 - (x0 + sh_ox), sy1 - (y0 + sh_oy)
        dark = 1.0 - (sh_blur[soy1:soy1 + (sy2 - sy1), sox1:sox1 + (sx2 - sx1)].astype(np.float32) / 255.0) * 0.56
        canvas[sy1:sy2, sx1:sx2] = (canvas[sy1:sy2, sx1:sx2].astype(np.float32) * dark[:, :, None]).astype(np.uint8)

    x1, y1, x2, y2 = max(0, x0), max(0, y0), min(cw, x0 + diag), min(ch, y0 + diag)
    if x2 > x1 and y2 > y1:
        ox1, oy1 = x1 - x0, y1 - y0
        crop = rot[oy1:oy1 + (y2 - y1), ox1:ox1 + (x2 - x1)]
        alpha = (crop[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        roi = canvas[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = (roi * (1.0 - alpha) + crop[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)


def _get_polaroid_trajectories(n_cards, sc_dur, w, s, scene_seed):
    key = (n_cards, round(float(sc_dur), 3), w, round(float(s), 4), int(scene_seed))
    cached = _POLAROID_TRAJECTORY_CACHE.get(key)
    if cached is not None:
        return cached

    rng = np.random.default_rng(1991 + int(scene_seed))
    tiers = (0.80, 0.96, 1.14)
    trajectories = []
    for i in range(n_cards):
        z = tiers[i % 3]
        if i < 5:
            t_spawn = -1.35 + i * 0.25
        else:
            t_spawn = ((i - 5) / float(max(1, n_cards - 5))) * max(0.5, sc_dur - 0.8) + float(rng.uniform(-0.12, 0.12))

        x0 = (0.09 + ((i * 0.6180339887) % 1.0) * 0.82) * w
        vx0 = float(rng.uniform(-75.0, 75.0)) * s
        vy0 = float(rng.uniform(165.0, 265.0)) * s * (0.9 + 0.15 * z)
        flutter_freq = float(rng.uniform(1.8, 3.3))
        flutter_amp = float(rng.uniform(18.0, 42.0)) * s
        phase = float(rng.uniform(0.0, math.tau))
        angle0 = float(rng.uniform(-22.0, 22.0))
        omega = float(rng.uniform(-24.0, 24.0))

        trajectories.append((z, i, t_spawn, x0, vx0, vy0, flutter_freq, flutter_amp, phase, angle0, omega))

    cache_put(_POLAROID_TRAJECTORY_CACHE, key, trajectories, max_size=32)
    return trajectories


def render_polaroid_rain_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 7.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel, factor=0.82)

    img_refs = _normalize_image_list(sc)
    stamps = list(sc.get("stamps") or sc.get("labels") or [])
    s = scale_factor(w, h, min_scale=0.42)
    gravity_scale = float(sc.get("gravity", 0.38))

    n_cards = max(18, min(36, int(round(sc_dur * 3.8))))
    base_pw, base_ph = int(285 * s), int(340 * s)

    g_acc = 1280.0 * gravity_scale * s
    drag_y = 0.34
    v_term = g_acc / drag_y

    trajectories = _get_polaroid_trajectories(n_cards, sc_dur, w, s, sc.get("scene_seed", 0))

    particles = []
    for z, i, t_spawn, x0, vx0, vy0, flutter_freq, flutter_amp, phase, angle0, omega in trajectories:
        dt = t_rel - t_spawn
        if dt < 0.0:
            continue

        exp_k = math.exp(-drag_y * dt)
        y_pos = (-base_ph * z * 0.65) + v_term * dt + ((vy0 - v_term) / drag_y) * (1.0 - exp_k)
        if y_pos > h + base_ph * 0.85:
            continue

        x_pos = x0 + vx0 * ((1.0 - math.exp(-0.45 * dt)) / 0.45) + flutter_amp * math.sin(flutter_freq * dt + phase)
        angle = angle0 + omega * dt + 6.5 * math.cos(flutter_freq * dt + phase)

        ref = img_refs[i % len(img_refs)]
        stamp_txt = str(stamps[i]) if i < len(stamps) else ""
        particles.append((z, i, ref, stamp_txt, x_pos, y_pos, angle))

    particles.sort(key=lambda p: (p[0], p[1]))

    for z, i, ref, stamp_txt, cx, cy, angle in particles:
        pw = max(60, int(round(base_pw * z)))
        ph = max(72, int(round(base_ph * z)))
        c_key = (str(ref), pw, ph, stamp_txt)
        card_rgba = _POLAROID_CARD_CACHE.get(c_key)
        if card_rgba is None:
            card_rgba = _build_polaroid_rgba(asset_catalog, ref, pw, ph, stamp_txt=stamp_txt)
            cache_put(_POLAROID_CARD_CACHE, c_key, card_rgba, max_size=96)
        _composite_rotated_polaroid(canvas, card_rgba, cx, cy, angle, s * z)


def _build_redacted_doc_card(card_w, card_h, sc, asset_catalog):
    s = scale_factor(card_w, card_h, min_scale=0.45) * 1.15
    paper = np.full((card_h, card_w, 3), (218, 228, 232), dtype=np.uint8)
    rng = np.random.default_rng(999)
    grain = cv2.resize(rng.normal(0.0, 4.0, (card_h // 2, card_w // 2)).astype(np.float32), (card_w, card_h))
    paper = np.clip(paper.astype(np.float32) + grain[:, :, None], 0, 255).astype(np.uint8)

    pil_bg = PIL_Image.fromarray(cv2.cvtColor(paper, cv2.COLOR_BGR2RGB)).convert("RGBA")
    dr = ImageDraw.Draw(pil_bg)

    ink, muted = (22, 24, 28, 255), (84, 88, 96, 255)
    pad_x, pad_y = max(32, int(64 * s)), max(28, int(44 * s))
    inner_w = card_w - pad_x * 2

    doc_type = str(sc.get("doc_type", "CONFIDENTIAL ARCHIVE MEMORANDUM")).upper()
    doc_id = str(sc.get("doc_id", "CASE NO. 1985-01")).upper()
    font_tag = get_modern_font(size=max(12, int(17 * s)), bold=True)
    id_w = dr.textbbox((0, 0), doc_id, font=font_tag)[2]
    font_tag_l, tag_bb = _fit_single_line_font(dr, doc_type, None, max(60, inner_w - id_w - int(24 * s)), max(12, int(17 * s)), min_px=9, bold=True)

    cur_y = pad_y
    dr.text((pad_x, cur_y), doc_type, font=font_tag_l, fill=(175, 28, 28, 255))
    dr.text((card_w - pad_x - id_w, cur_y), doc_id, font=font_tag, fill=muted)
    cur_y += max(20, tag_bb[3] + max(6, int(10 * s)))
    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=ink, width=2)
    cur_y += max(14, int(18 * s))

    img_ref = _pick_first_image(sc)
    text_w = inner_w
    if img_ref is not None:
        pic_w = int(inner_w * 0.25)
        pic_h = int(pic_w * 1.15)
        text_w = inner_w - pic_w - max(24, int(36 * s))
        try:
            photo = fit_image(asset_catalog.load_image(img_ref), pic_w, pic_h, mode="cover")
            gray = cv2.cvtColor(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            px = card_w - pad_x - pic_w
            pil_bg.paste(PIL_Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_BGR2RGB)).convert("RGBA"), (px, cur_y))
            dr.rectangle([px, cur_y, px + pic_w - 1, cur_y + pic_h - 1], outline=ink, width=2)
        except Exception:
            text_w = inner_w

    font_head, head_lines, h_lh = _fit_wrapped_block(
        dr, str(sc.get("headline", "INTERNAL RECORD")).upper(), None,
        text_w, max_lines=2, max_px=max(20, int(34 * s)), min_px=max(16, int(22 * s)), bold=True,
    )
    for hl in head_lines:
        dr.text((pad_x, cur_y), hl, font=font_head, fill=ink)
        cur_y += h_lh
    cur_y += max(12, int(18 * s))

    paragraphs = [p.strip() for p in str(sc.get("body", "")).strip().split("\n") if p.strip()]
    phrases = sc.get("redact_phrases") or sc.get("highlights") or []
    max_y = card_h - pad_y
    avail_h = max(60, max_y - cur_y)

    font_body, _, body_lh, para_gap, _ = _select_best_body_font(
        dr, paragraphs, phrases, [(text_w, avail_h)], s, "serif_body",
        min_px=int(13 * s), max_px=int(25 * s), use_dropcap=False,
    )

    redact_rects = []
    for para in paragraphs:
        if cur_y + body_lh > max_y:
            break
        cur_y, _, rects = layout_paragraph_tokens(
            dr, tokenize_with_highlights(para, phrases), font_body, text_w, pad_x, cur_y, body_lh, max_y, ink
        )
        redact_rects.extend(rects)
        cur_y += para_gap

    dr.rectangle([0, 0, card_w - 1, card_h - 1], outline=(90, 90, 86, 255), width=2)
    return cv2.cvtColor(np.array(pil_bg.convert("RGB")), cv2.COLOR_RGB2BGR), redact_rects


def _build_stamp_rgba(stamp_txt, s):
    if not PIL_AVAILABLE or not stamp_txt:
        return None
    font_st = get_modern_font(size=max(24, int(42 * s)), bold=True, display=True)
    if not font_st:
        return None
    m_dr = ImageDraw.Draw(PIL_Image.new("RGBA", (10, 10)))
    bb = m_dr.textbbox((0, 0), stamp_txt, font=font_st)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]
    pad_x = int(24 * s)
    pad_y = int(16 * s)
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    img = PIL_Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    red = (195, 26, 28, 230)
    dr.rounded_rectangle([3, 3, bw - 4, bh - 4], radius=6, outline=red, width=max(3, int(5 * s)))
    dr.text((pad_x - bb[0], pad_y - bb[1]), stamp_txt, font=font_st, fill=red)
    rot = img.rotate(14, expand=True, resample=PIL_Image.BICUBIC)
    return cv2.cvtColor(np.array(rot), cv2.COLOR_RGBA2BGRA)


def render_redacted_doc_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 5.8)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    card_w, card_h = int(w * 0.74), int(h * 0.80)
    phrases = tuple(sc.get("redact_phrases") or sc.get("highlights") or ())
    img_ref = _pick_first_image(sc)
    key = ("redact_v2", w, h, str(sc.get("doc_type", "")), str(sc.get("doc_id", "")), str(sc.get("headline", "")), str(sc.get("body", "")), phrases, str(img_ref))

    cached = _REDACTED_CACHE.get(key)
    if cached is None and PIL_AVAILABLE:
        cached = _build_redacted_doc_card(card_w, card_h, sc, asset_catalog)
        cache_put(_REDACTED_CACHE, key, cached, max_size=32)
    if cached is None:
        return

    base_card, redact_rects = cached
    slide_dur = min(0.75, sc_dur * 0.24)
    slide_p = ease_out_back(t_rel / max(1e-4, slide_dur), s=1.12) if t_rel < slide_dur else 1.0

    reveal_p = ease_in_out_cubic(np.clip((t_rel - slide_dur * 0.75) / max(1.0, sc_dur * 0.45), 0.0, 1.0))
    card = apply_yellow_highlighter_sweep(base_card, redact_rects, reveal_p)

    if redact_rects and reveal_p < 0.999:
        widths = [max(1, r[2] - r[0]) for r in redact_rects]
        uncovered_px = reveal_p * sum(widths)
        acc = 0.0
        for (x1, y1, x2, y2), rw in zip(redact_rects, widths):
            if acc + rw <= uncovered_px:
                acc += rw
                continue
            bar_x1 = x1 + max(0, int(round(max(0.0, uncovered_px - acc))))
            cv2.rectangle(card, (bar_x1, y1), (x2, y2), (18, 18, 20), -1)
            acc += rw

    stamp_txt = str(sc.get("stamp", "DECLASSIFIED")).upper()
    stamp_t0 = sc_dur * 0.54
    if stamp_txt and t_rel >= stamp_t0:
        s = scale_factor(w, h, min_scale=0.45)
        st_rgba = _build_stamp_rgba(stamp_txt, s)
        if st_rgba is not None:
            st_p = min(1.0, (t_rel - stamp_t0) / 0.28)
            st_scale = 2.4 - 1.4 * ease_out_cubic(st_p)
            sw = max(8, int(round(st_rgba.shape[1] * st_scale)))
            sh = max(8, int(round(st_rgba.shape[0] * st_scale)))
            st_res = cv2.resize(st_rgba, (sw, sh), interpolation=cv2.INTER_LINEAR)
            target_cx = card_w - int(54 * s) - st_rgba.shape[1] // 2
            target_cy = card_h - int(48 * s) - st_rgba.shape[0] // 2
            sx = target_cx - sw // 2
            sy = target_cy - sh // 2
            x1, y1, x2, y2 = max(0, sx), max(0, sy), min(card_w, sx + sw), min(card_h, sy + sh)
            if x2 > x1 and y2 > y1:
                crop = st_res[y1 - sy:y2 - sy, x1 - sx:x2 - sx]
                a = (crop[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
                card[y1:y2, x1:x2] = (card[y1:y2, x1:x2].astype(np.float32) * (1.0 - a) + crop[:, :, :3].astype(np.float32) * a).astype(np.uint8)

    cur_y = int(round((h + 45) + (((h - card_h) // 2) - (h + 45)) * slide_p))
    blit_panel_clipped(canvas, card, (w - card_w) // 2, cur_y, blur_radius=44, opacity=0.76, offset_y=16)


def render_versus_split_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 5.2)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel, factor=0.65)

    s = scale_factor(w, h, min_scale=0.42)
    margin, gap = int(w * 0.03), int(w * 0.018)
    panel_w = (w - margin * 2 - gap) // 2
    panel_h = int(h * 0.80)
    ty = (h - panel_h) // 2

    p_l = ease_out_back(min(1.0, t_rel / 0.60))
    p_r = ease_out_back(min(1.0, max(0.0, t_rel - 0.14) / 0.60))
    lx = int(margin - int(w * 0.35) * (1.0 - p_l))
    rx = int(margin + panel_w + gap + int(w * 0.35) * (1.0 - p_r))

    imgs = sc.get("images")
    l_ref = sc["left_image"] if sc.get("left_image") is not None else (imgs[0] if imgs else 0)
    r_ref = sc["right_image"] if sc.get("right_image") is not None else (imgs[1] if imgs and len(imgs) > 1 else l_ref)

    lp = fit_image(asset_catalog.load_image(l_ref), panel_w, panel_h, mode="cover")
    rp = fit_image(asset_catalog.load_image(r_ref), panel_w, panel_h, mode="cover")
    draw_hairline_border(lp, color=COLOR_WHITE, thickness=1, alpha=0.5)
    draw_hairline_border(rp, color=COLOR_WHITE, thickness=1, alpha=0.5)

    if PIL_AVAILABLE:
        for panel, nm, sb in (
            (lp, str(sc.get("left_name", "")).upper(), str(sc.get("left_sub", "")).upper()),
            (rp, str(sc.get("right_name", "")).upper(), str(sc.get("right_sub", "")).upper()),
        ):
            if not nm:
                continue
            bar_h = int(96 * s)
            panel[-bar_h:, :] = (panel[-bar_h:, :].astype(np.float32) * 0.30).astype(np.uint8)
            pil_b = PIL_Image.new("RGBA", (panel_w, bar_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(pil_b)
            max_txt_w = max(40, panel_w - int(32 * s))
            font_n, n_bb = _fit_single_line_font(dr, nm, "display", max_txt_w, max(20, int(36 * s)), min_px=14, bold=True)
            nw = n_bb[2] - n_bb[0]
            dr.text(((panel_w - nw) // 2 - n_bb[0], int(14 * s)), nm, font=font_n, fill=(255, 255, 255, 255))
            if sb:
                font_s, s_bb = _fit_single_line_font(dr, sb, None, max_txt_w, max(11, int(16 * s)), min_px=9, bold=True)
                sw = s_bb[2] - s_bb[0]
                dr.text(((panel_w - sw) // 2 - s_bb[0], int(56 * s)), sb, font=font_s, fill=(212, 212, 216, 235))
            arr = np.array(pil_b)
            a = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
            panel[-bar_h:, :] = (panel[-bar_h:, :].astype(np.float32) * (1.0 - a) + cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32) * a).astype(np.uint8)

    blit_panel_clipped(canvas, lp, lx, ty, blur_radius=32, opacity=0.72, offset_y=12)
    blit_panel_clipped(canvas, rp, rx, ty, blur_radius=32, opacity=0.72, offset_y=12)

    vs_p = ease_out_back(min(1.0, max(0.0, t_rel - 0.32) / 0.45))
    if vs_p > 0.05 and PIL_AVAILABLE:
        vs_txt = str(sc.get("vs_text", "VS")).upper()
        rad = max(28, int(52 * s * vs_p))
        cx, cy = w // 2, h // 2
        cv2.circle(canvas, (cx, cy), rad + 4, (16, 16, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), rad, (186, 26, 36), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), rad, COLOR_WHITE, 2, cv2.LINE_AA)
        font_vs = get_modern_font(size=max(16, int(32 * s * vs_p)), bold=True, display=True)
        pil_v = PIL_Image.new("RGBA", (rad * 2, rad * 2), (0, 0, 0, 0))
        dr = ImageDraw.Draw(pil_v)
        vbb = dr.textbbox((0, 0), vs_txt, font=font_vs)
        vw, vh = vbb[2] - vbb[0], vbb[3] - vbb[1]
        dr.text((rad - vw // 2 - vbb[0], rad - vh // 2 - vbb[1]), vs_txt, font=font_vs, fill=(255, 255, 255, 255))
        arr = np.array(pil_v)
        a = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        x1, y1 = cx - rad, cy - rad
        canvas[y1:y1 + rad * 2, x1:x1 + rad * 2] = (
            canvas[y1:y1 + rad * 2, x1:x1 + rad * 2].astype(np.float32) * (1.0 - a)
            + cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32) * a
        ).astype(np.uint8)
