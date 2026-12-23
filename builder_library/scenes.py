"""
Classic scene renderers and unified DocumentaryRenderer dispatcher registering
all 19 documentary scene types.
"""

import math

import cv2
import numpy as np

from .components import (
    render_evidence_board_scene,
    render_social_post_scene,
    render_stat_counter_scene,
    render_timeline_scene,
    render_vertical_scroll_scene,
)
from .kinetic import (
    render_polaroid_rain_scene,
    render_redacted_doc_scene,
    render_versus_split_scene,
)
from .newspaper import (
    _fit_single_line_font,
    _fit_wrapped_block,
    _pick_first_image,
    render_newspaper_scene,
)
from .typography import (
    calc_progressive_units,
    draw_progressive_lines,
    draw_shadowed_text,
    get_measure_draw,
    get_modern_font,
    render_archival_overlays,
    wrap_text_lines,
)
from .visual_core import (
    COLOR_HAIRLINE,
    COLOR_OBSIDIAN,
    COLOR_SILVER,
    PIL_AVAILABLE,
    PIL_Image,
    ImageDraw,
    SceneType,
    apply_drop_shadow,
    blend_patch,
    blit_panel_clipped,
    cache_put,
    draw_hairline_border,
    ease_out_back,
    ease_out_cubic,
    fit_image,
    get_scene_ambient,
    init_ambient_canvas,
    ken_burns,
    pil_to_cv2_patch,
    render_panel_sequence,
    scale_factor,
)

_QUOTE_TEXT_CACHE = {}
_TYPEWRITER_TEXT_CACHE = {}


def _draw_broadcast_frame(canvas, raw_frame):
    w, h = canvas.shape[1], canvas.shape[0]
    canvas[:] = fit_image(raw_frame, w, h, mode="cover")


def _unwrap_split_side(val):
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], str):
        return val[0]
    return val


def render_rapid_montage_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 5.8)
    t_rel = prog * sc_dur
    refs = sc.get("images") if sc.get("images") is not None else sc.get("image")
    if refs is None:
        refs = [0]
    img_refs = list(refs) if isinstance(refs, (list, tuple)) else [refs]

    n = max(1, len(img_refs))
    slot_dur = sc_dur / float(n)
    slot_idx = min(n - 1, int(t_rel / max(1e-5, slot_dur)))
    local_p = np.clip((t_rel - slot_idx * slot_dur) / max(1e-5, slot_dur), 0.0, 1.0)

    photo = asset_catalog.load_image(img_refs[slot_idx])
    dir_flip = -1.0 if (slot_idx % 2 == 1) else 1.0
    frame_img = ken_burns(
        photo, w, h, local_p, zoom_start=1.00, zoom_end=1.08,
        pan_vec=(0.018 * dir_flip, 0.01 * (-dir_flip)), rot_deg=0.0, fill_panel=False,
    )

    if slot_idx > 0 and (slot_idx % 3 == 0) and local_p < 0.16:
        flash_amt = 0.28 * (1.0 - local_p / 0.16)
        frame_img = cv2.addWeighted(frame_img, 1.0 - flash_amt, np.full_like(frame_img, 255), flash_amt, 0)
    canvas[:] = frame_img


def render_video_montage_scene(canvas, asset_catalog, sc, t_sec, prog):
    sc_dur = sc.get("duration", 9.0)
    t_rel = prog * sc_dur
    vids = sc.get("video_ids") or ([sc.get("video_id")] if sc.get("video_id") is not None else [])
    assert vids, "video_montage scene requires 'video_ids'"

    n = max(1, len(vids))
    slot_dur = sc_dur / float(n)
    slot_idx = min(n - 1, int(t_rel / max(1e-5, slot_dur)))
    local_t = max(0.0, t_rel - slot_idx * slot_dur)

    cid = str(vids[slot_idx])
    raw_frame = asset_catalog.read_raw_video_frame_at_time(cid, local_t)
    assert raw_frame is not None, f"Video frame was None for '{cid}'."
    _draw_broadcast_frame(canvas, raw_frame)

    if sc.get("flash_cuts", True) and slot_idx > 0 and local_t < 0.14:
        flash_amt = 0.40 * (1.0 - local_t / 0.14)
        canvas[:] = cv2.addWeighted(canvas, 1.0 - flash_amt, np.full_like(canvas, 255), flash_amt, 0)


def render_hero_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    img_refs = sc.get("images") if sc.get("images") is not None else sc.get("image")
    assert img_refs is not None, "hero_ken_burns scene requires 'images' or 'image'"
    sc_dur = sc.get("duration", 6.0)
    default_zoom = (1.00, 1.05) if (sc.get("scene_seed", 0) % 2 == 0) else (1.05, 1.00)
    canvas[:] = render_panel_sequence(
        asset_catalog, img_refs, w, h, prog * sc_dur, sc_dur,
        zoom_range=sc.get("zoom", default_zoom), pan_base=sc.get("pan", (0.015, 0.008)),
        rot_deg=0.0, fill_panel=False,
    )


def render_split_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    margin, gap, panel_h = int(w * 0.025), int(w * 0.012), int(h * 0.86)
    panel_w = (w - 2 * margin - gap) // 2
    lx = (w - (panel_w * 2 + gap)) // 2
    rx = lx + panel_w + gap
    target_y = (h - panel_h) // 2

    p_left = ease_out_back(min(1.0, max(0.0, t_rel) / 0.85))
    p_right = ease_out_back(min(1.0, max(0.0, t_rel - 0.18) / 0.85))
    travel_y, travel_x = int(h * 0.20), int(w * 0.04)

    lp = render_panel_sequence(
        asset_catalog, _unwrap_split_side(sc["left"]), panel_w, panel_h, t_rel, sc_dur,
        zoom_range=sc.get("zoom", (1.0, 1.04)), pan_base=(-0.012, 0.008), fill_panel=True,
    )
    rp = render_panel_sequence(
        asset_catalog, _unwrap_split_side(sc["right"]), panel_w, panel_h, t_rel, sc_dur,
        zoom_range=sc.get("zoom", (1.0, 1.04)), pan_base=(0.012, -0.008), fill_panel=True,
    )

    blit_panel_clipped(canvas, lp, int(lx - travel_x * (1.0 - p_left)), int(target_y - travel_y * (1.0 - p_left)), blur_radius=30, opacity=0.68, offset_y=12)
    blit_panel_clipped(canvas, rp, int(rx + travel_x * (1.0 - p_right)), int(target_y + travel_y * (1.0 - p_right)), blur_radius=30, opacity=0.68, offset_y=12)

    p_line = ease_out_cubic(min(1.0, max(0.0, t_rel - 0.20) / 0.60))
    if p_line > 0.01:
        line_half = int((panel_h // 2) * p_line)
        cv2.line(canvas, (w // 2, h // 2 - line_half), (w // 2, h // 2 + line_half), COLOR_SILVER, 1, cv2.LINE_AA)


def render_quote_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    scale_f = scale_factor(w, h, min_scale=0.40)
    sc_dur = sc.get("duration", 4.8)
    t_rel = prog * sc_dur

    img_ref = _pick_first_image(sc)
    if img_ref is not None:
        kb_photo = ken_burns(asset_catalog.load_image(img_ref), w, h, prog, zoom_start=1.0, zoom_end=1.05, pan_vec=(0.01, 0.005), fill_panel=True)
        ambient_frame = get_scene_ambient(asset_catalog, w, h, sc, t_rel)
        cv2.convertScaleAbs(cv2.addWeighted(ambient_frame, 0.35, kb_photo, 0.65, 0), dst=canvas, alpha=0.55, beta=0)
    else:
        init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    cw, ch = int(w * 0.82), int(h * 0.52)
    cx, cy = (w - cw) // 2, (h - ch) // 2 - int(10 * scale_f)

    roi = canvas[cy:cy + ch, cx:cx + cw]
    roi_small = cv2.resize(roi, (max(16, cw // 4), max(16, ch // 4)), interpolation=cv2.INTER_LINEAR)
    blurred_roi = cv2.resize(cv2.GaussianBlur(roi_small, (9, 9), 0), (cw, ch), interpolation=cv2.INTER_LINEAR)
    acrylic = np.clip(blurred_roi.astype(np.float32) * 0.30 + np.array(COLOR_OBSIDIAN, dtype=np.float32) * 0.70, 0, 255).astype(np.uint8)

    apply_drop_shadow(canvas, cx, cy, cw, ch, blur_radius=35, opacity=0.75, offset_y=14)
    canvas[cy:cy + ch, cx:cx + cw] = acrylic
    cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), (70, 70, 75), 1, cv2.LINE_AA)

    clean_quote = str(sc.get("quote", "")).strip()
    speaker = str(sc.get("speaker", "")).strip()
    mode = sc.get("mode", "word")
    reveal_dur = max(1.1, min(2.1, sc_dur * 0.48))
    p = float(np.clip((t_rel - 0.12) / reveal_dur, 0.0, 1.0))

    if PIL_AVAILABLE:
        try:
            dr_m = get_measure_draw()
            max_inner_w = cw - int(90 * scale_f)
            spk_h = int(36 * scale_f) if speaker else 0
            max_quote_h = ch - spk_h - int(40 * scale_f)

            font_quote, full_lines, line_h = _fit_wrapped_block(
                dr_m, clean_quote, None, max_inner_w, max_lines=4,
                max_px=max(18, int(34 * scale_f)), min_px=max(14, int(22 * scale_f)), bold=True,
            )
            font_speaker = get_modern_font(size=max(11, int(18 * scale_f)), bold=True)

            shown_count, total_units = calc_progressive_units(full_lines, mode, p)
            typing_active = (shown_count < total_units) or (t_rel < reveal_dur + 0.35)
            cursor_on = typing_active and ((int(t_rel * 8.0) % 2) == 0)
            show_speaker = bool(speaker and p >= 0.85)

            cache_key = (cw, ch, clean_quote, speaker, mode, shown_count, cursor_on, show_speaker)
            cached = _QUOTE_TEXT_CACHE.get(cache_key)
            if cached is not None:
                blend_patch(canvas, cached[0], cached[1], cx, cy)
                return

            card = PIL_Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            dr = ImageDraw.Draw(card)
            start_y = (ch - (len(full_lines) * line_h + spk_h)) // 2
            cursor_pos = draw_progressive_lines(
                dr, full_lines, font_quote, shown_count, mode, start_y, line_h, cw,
                cursor_gap_x=int(4 * scale_f), typing_active=True,
            )

            if cursor_on and cursor_pos is not None and mode == "char":
                dr.rectangle([cursor_pos[0], cursor_pos[1] + int(4 * scale_f), cursor_pos[0] + max(3, int(4 * scale_f)), cursor_pos[1] + int(line_h * 0.72)], fill=(255, 255, 255, 245))
            if show_speaker:
                spk_str = f"- {speaker.upper()}"
                dr.text(((cw - dr.textbbox((0, 0), spk_str, font=font_speaker)[2]) // 2, start_y + len(full_lines) * line_h + int(18 * scale_f)), spk_str, font=font_speaker, fill=(212, 212, 216, 245))

            patch_bgr, alpha_mask = pil_to_cv2_patch(card)
            cache_put(_QUOTE_TEXT_CACHE, cache_key, (patch_bgr, alpha_mask), max_size=256)
            blend_patch(canvas, patch_bgr, alpha_mask, cx, cy)
        except Exception:
            pass


def render_typewriter_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    scale_f = scale_factor(w, h, min_scale=0.40)
    sc_dur = sc.get("duration", 4.2)
    t_rel = prog * sc_dur
    ambient_frame = get_scene_ambient(asset_catalog, w, h, sc, t_rel)

    img_ref = _pick_first_image(sc)
    if img_ref is not None:
        kb_photo = ken_burns(asset_catalog.load_image(img_ref), w, h, prog, zoom_start=1.0, zoom_end=1.05, pan_vec=(0.01, 0.005), fill_panel=True)
        bg_mix = cv2.addWeighted(ambient_frame, 0.45, kb_photo, 0.55, 0)
    else:
        bg_mix = ambient_frame
    cv2.convertScaleAbs(bg_mix, dst=canvas, alpha=0.58, beta=0)

    year_text = str(sc.get("year", "")).strip().upper()
    main_text = str(sc.get("text", "") or sc.get("quote", "")).strip().upper()
    sub_text = str(sc.get("sub_text", "") or sc.get("speaker", "")).strip().upper()
    mode = sc.get("mode", "char")

    year_shown = max(0, int(math.ceil(float(np.clip((t_rel - 0.06) / 0.40, 0.0, 1.0)) * len(year_text)))) if year_text else 0
    main_start = 0.25 if year_text else 0.10
    main_dur = max(0.95, min(1.85, sc_dur * 0.44))
    main_p = float(np.clip((t_rel - main_start) / main_dur, 0.0, 1.0))
    sub_shown = max(0, int(math.ceil(float(np.clip((t_rel - (main_start + main_dur * 0.78)) / 0.40, 0.0, 1.0)) * len(sub_text)))) if sub_text else 0
    rule_p = ease_out_cubic(min(1.0, max(0.0, t_rel - 0.08) / 0.48))

    if PIL_AVAILABLE:
        try:
            dr_m = get_measure_draw()
            font_year = get_modern_font(size=max(24, int(54 * scale_f)), style="editorial", weight=800)
            font_main, full_lines, line_h = _fit_wrapped_block(
                dr_m, main_text, "editorial", int(w * 0.82), max_lines=4,
                max_px=max(28, int(66 * scale_f)), min_px=max(20, int(34 * scale_f)), weight=800,
            )
            font_sub = get_modern_font(size=max(14, int(24 * scale_f)), bold=True)

            shown_count, total_units = calc_progressive_units(full_lines, mode, main_p)
            typing_active = (t_rel >= main_start) and ((shown_count < total_units) or (t_rel < main_start + main_dur + 0.30))
            cursor_on = typing_active and ((int(t_rel * 9.0) % 2) == 0)
            rule_steps = int(round(rule_p * 24))

            cache_key = ("tw_v3", w, h, year_text, main_text, sub_text, mode, year_shown, shown_count, sub_shown, cursor_on, rule_steps)
            cached = _TYPEWRITER_TEXT_CACHE.get(cache_key)
            if cached is not None:
                blend_patch(canvas, cached[0], cached[1], 0, 0)
                return

            card = PIL_Image.new("RGBA", (w, h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(card)
            year_h = int(64 * scale_f) if year_text else 0
            rule_gap = int(24 * scale_f)
            main_h = max(1, len(full_lines)) * line_h
            sub_h = int(44 * scale_f) if sub_text else 0
            cur_y = (h - (year_h + rule_gap + main_h + sub_h)) // 2

            if year_text:
                if year_shown > 0:
                    draw_shadowed_text(dr, ((w - dr.textbbox((0, 0), year_text, font=font_year)[2]) // 2, cur_y), year_text[:year_shown], font_year, (255, 255, 255, 255))
                cur_y += year_h

            rule_half = int((w * 0.16) * (rule_steps / 24.0))
            if rule_half > 2:
                ry = cur_y + int(4 * scale_f)
                dr.rectangle([w // 2 - rule_half, ry, w // 2 + rule_half, ry + max(2, int(3 * scale_f))], fill=(255, 255, 255, 240))
            cur_y += rule_gap

            cursor_pos = draw_progressive_lines(
                dr, full_lines, font_main, shown_count, mode, cur_y, line_h, w,
                shadow_offset=(3, 3), shadow_fill=(0, 0, 0, 230),
                cursor_gap_x=int(6 * scale_f if mode == "char" else 8 * scale_f), typing_active=(t_rel >= main_start),
            )
            if cursor_on and cursor_pos is not None:
                dr.rectangle([cursor_pos[0], cursor_pos[1] + int(6 * scale_f), cursor_pos[0] + max(4, int(6 * scale_f)), cursor_pos[1] + int(line_h * 0.74)], fill=(255, 255, 255, 245))
            cur_y += main_h + int(18 * scale_f)

            if sub_text and sub_shown > 0:
                draw_shadowed_text(dr, ((w - dr.textbbox((0, 0), sub_text, font=font_sub)[2]) // 2, cur_y), sub_text[:sub_shown], font_sub, (220, 222, 228, 240), shadow_fill=(0, 0, 0, 210))

            patch_bgr, alpha_mask = pil_to_cv2_patch(card)
            cache_put(_TYPEWRITER_TEXT_CACHE, cache_key, (patch_bgr, alpha_mask), max_size=256)
            blend_patch(canvas, patch_bgr, alpha_mask, 0, 0)
        except Exception:
            pass


def render_spotlight_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    refs = sc.get("images") if sc.get("images") is not None else sc.get("image")
    if refs is None:
        refs = [0]
    img_refs = list(refs) if isinstance(refs, (list, tuple)) else [refs]

    photo = asset_catalog.load_image(img_refs[min(len(img_refs) - 1, int(t_rel / (sc_dur / float(len(img_refs)))))])
    ih, iw = photo.shape[:2]
    scale_fit = min((w * 0.82) / float(iw), (h * 0.88) / float(ih))

    slide_in_time = 0.95
    if t_rel < slide_in_time:
        ease = ease_out_back(t_rel / slide_in_time)
        z = 1.04 - 0.04 * ease
    else:
        ease = 1.0
        z = 1.0 + 0.02 * ((t_rel - slide_in_time) / max(0.001, sc_dur - slide_in_time))

    fg_w, fg_h = max(1, int(round(iw * scale_fit * z))), max(1, int(round(ih * scale_fit * z)))
    fg_resized = cv2.resize(photo, (fg_w, fg_h), interpolation=cv2.INTER_LINEAR)
    draw_hairline_border(fg_resized, color=COLOR_HAIRLINE, thickness=1, alpha=0.40)
    cur_y = int(round((h + 40) + (((h - fg_h) // 2) - (h + 40)) * ease))
    blit_panel_clipped(canvas, fg_resized, (w - fg_w) // 2, cur_y, blur_radius=44, opacity=0.72, offset_y=14)


def render_triptych_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    images = sc.get("images")
    if images is None:
        images = [sc.get("image", 0)]
    images = list(images) if isinstance(images, (list, tuple)) else [images]
    n_imgs = max(1, len(images))

    panel_h, margin, gap = int(h * 0.86), int(w * 0.025), int(w * 0.012)
    panel_w = (w - 2 * margin - (n_imgs - 1) * gap) // n_imgs
    start_x, target_y = (w - (n_imgs * panel_w + (n_imgs - 1) * gap)) // 2, (h - panel_h) // 2
    delays = {idx: step * 0.16 for step, idx in enumerate([1, 0, 2] if n_imgs == 3 else list(range(n_imgs)))}

    for i, it in enumerate(images):
        p_ease = ease_out_back(min(1.0, max(0.0, t_rel - delays.get(i, i * 0.16)) / 0.85))
        direction_x = -1 if i == 0 else (1 if i == 2 else 0)
        px = int(start_x + i * (panel_w + gap) + direction_x * int(w * 0.05) * (1.0 - p_ease))
        py = int(target_y + int(h * 0.20) * (1.0 - p_ease))
        panel = render_panel_sequence(
            asset_catalog, it[0] if isinstance(it, (list, tuple)) else it, panel_w, panel_h, t_rel, sc_dur,
            zoom_range=sc.get("zoom", (1.0, 1.04)), pan_base=(0.01 * (i - 1), 0.008), fill_panel=True,
        )
        blit_panel_clipped(canvas, panel, px, py, blur_radius=30, opacity=0.68, offset_y=12)


def render_quad_grid_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    grid_images = sc.get("grid_images")
    if grid_images is None:
        grid_images = [0, 1, 2, 3]
    grid_images = list(grid_images) if isinstance(grid_images, (list, tuple)) else [grid_images]

    pad_x, pad_y, gutter = int(w * 0.015), int(h * 0.02), int(w * 0.008)
    gw, gh = (w - pad_x * 2 - gutter) // 2, (h - pad_y * 2 - gutter) // 2
    sx, sy = (w - (gw * 2 + gutter)) // 2, (h - (gh * 2 + gutter)) // 2
    dock_targets = [(sx, sy), (sx + gw + gutter, sy), (sx, sy + gh + gutter), (sx + gw + gutter, sy + gh + gutter)]

    n_items = min(4, len(grid_images))
    beat_dur = (sc_dur * 0.65) / float(n_items)

    def _hero_rect(img_ref):
        im = asset_catalog.load_image(img_ref)
        ih0, iw0 = im.shape[:2]
        s_fit = min((w * 0.84) / float(iw0), (h * 0.88) / float(ih0))
        hw, hh = max(10, int(round(iw0 * s_fit))), max(10, int(round(ih0 * s_fit)))
        return (w - hw) // 2, (h - hh) // 2, hw, hh

    active_hero_idx = -1
    for i in range(n_items):
        t_start = i * beat_dur
        if t_rel < t_start:
            continue
        elapsed = t_rel - t_start
        if elapsed < beat_dur * 0.45:
            active_hero_idx = i
            continue

        gx, gy = dock_targets[i]
        if elapsed >= beat_dur:
            panel = render_panel_sequence(asset_catalog, [grid_images[i]], gw, gh, t_rel, sc_dur, zoom_range=(1.0, 1.04), pan_base=(0.01 * (i % 2 - 0.5), 0.01), fill_panel=True)
            blit_panel_clipped(canvas, panel, gx, gy, blur_radius=25, opacity=0.60, offset_y=6)
        else:
            hx, hy, hw, hh = _hero_rect(grid_images[i])
            dp = ease_out_cubic((elapsed - beat_dur * 0.45) / (beat_dur * 0.55))
            panel = render_panel_sequence(asset_catalog, [grid_images[i]], max(10, int(hw + (gw - hw) * dp)), max(10, int(hh + (gh - hh) * dp)), t_rel, sc_dur, zoom_range=(1.0, 1.04), pan_base=(0.01 * (i % 2 - 0.5), 0.01), fill_panel=True)
            blit_panel_clipped(canvas, panel, int(hx + (gx - hx) * dp), int(hy + (gy - hy) * dp), blur_radius=35, opacity=0.70, offset_y=10)

    if active_hero_idx >= 0:
        elapsed = t_rel - active_hero_idx * beat_dur
        zoom_settle = 1.03 - 0.03 * ease_out_back(min(1.0, elapsed / (beat_dur * 0.45)))
        _, _, hw, hh = _hero_rect(grid_images[active_hero_idx])
        cur_hw, cur_hh = int(hw * zoom_settle), int(hh * zoom_settle)
        hero_panel = render_panel_sequence(asset_catalog, [grid_images[active_hero_idx]], cur_hw, cur_hh, t_rel, sc_dur, zoom_range=(1.0, 1.03), pan_base=(0.005, 0.005), fill_panel=True)
        blit_panel_clipped(canvas, hero_panel, (w - cur_hw) // 2, (h - cur_hh) // 2, blur_radius=48, opacity=0.78, offset_y=14)


def render_video_broadcast_scene(canvas, asset_catalog, sc, t_sec, prog):
    if sc.get("video_ids"):
        render_video_montage_scene(canvas, asset_catalog, sc, t_sec, prog)
        return
    cid = str(sc.get("video_id", ""))
    raw_frame = asset_catalog.read_raw_video_frame_at_time(cid, prog * sc.get("duration", 6.0))
    assert raw_frame is not None, f"Video frame was None for '{cid}'."
    _draw_broadcast_frame(canvas, raw_frame)


class DocumentaryRenderer:
    _handlers = {
        SceneType.RAPID_MONTAGE: render_rapid_montage_scene,
        SceneType.VIDEO_MONTAGE: render_video_montage_scene,
        SceneType.HERO_KEN_BURNS: render_hero_scene,
        SceneType.SPLIT: render_split_scene,
        SceneType.QUOTE_CARD: render_quote_scene,
        SceneType.TYPEWRITER_CARD: render_typewriter_scene,
        SceneType.SPOTLIGHT: render_spotlight_scene,
        SceneType.TRIPTYCH: render_triptych_scene,
        SceneType.QUAD_GRID: render_quad_grid_scene,
        SceneType.VIDEO_BROADCAST: render_video_broadcast_scene,
        SceneType.NEWSPAPER_ARTICLE: render_newspaper_scene,
        SceneType.VERTICAL_SCROLL: render_vertical_scroll_scene,
        SceneType.TIMELINE: render_timeline_scene,
        SceneType.EVIDENCE_BOARD: render_evidence_board_scene,
        SceneType.STAT_COUNTER: render_stat_counter_scene,
        SceneType.SOCIAL_POST: render_social_post_scene,
        SceneType.POLAROID_RAIN: render_polaroid_rain_scene,
        SceneType.REDACTED_DOC: render_redacted_doc_scene,
        SceneType.VERSUS_SPLIT: render_versus_split_scene,
    }

    @classmethod
    def register(cls, scene_type):
        def decorator(fn):
            cls._handlers[scene_type] = fn
            return fn
        return decorator

    @classmethod
    def render_scene(cls, canvas, asset_catalog, sc, t_sec, prog):
        stype = sc.get("type", SceneType.HERO_KEN_BURNS)
        handler = cls._handlers.get(stype)
        if handler is None:
            raise ValueError(f"Unknown scene type: {stype!r}")
        handler(canvas, asset_catalog, sc, t_sec, prog)
        render_archival_overlays(canvas, sc, prog, sc.get("duration", 6.0), t_sec=t_sec)
