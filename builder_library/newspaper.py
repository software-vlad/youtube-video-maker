"""
Realistic Newspaper & Online News Article renderer:
- style="vintage": aged newsprint grain, fold crease, Blackletter masthead,
  dateline rules, drop-cap 2-column broadsheet, and warm press wire photo.
- style="online": modern digital browser frame, publication wordmark, breaking
  pill, sharp editorial typography, and featured news image.
- Both animate bottom-up into frame with auto-fitted body typography and
  proportional photo sizing to eliminate excess whitespace, plus a smooth
  left-to-right yellow highlighter sweep over key quote substrings.
"""

import math
import re

import cv2
import numpy as np

from .typography import get_modern_font, wrap_text_lines
from .visual_core import (
    PIL_AVAILABLE,
    PIL_Image,
    ImageDraw,
    blit_panel_clipped,
    cache_put,
    ease_in_out_cubic,
    ease_out_back,
    fit_image,
    init_ambient_canvas,
)

_NEWSPAPER_CACHE = {}


def _pick_first_image(sc):
    if sc.get("image") is not None:
        return sc.get("image")
    imgs = sc.get("images")
    if isinstance(imgs, (list, tuple)) and len(imgs) > 0:
        return imgs[0]
    return None


def _fit_single_line_font(dr, text, style, max_w, max_px, min_px=10, bold=False, weight=None):
    px = max(min_px, int(max_px))
    while px > min_px:
        font = get_modern_font(size=px, bold=bold, style=style, weight=weight)
        bb = dr.textbbox((0, 0), text, font=font)
        if (bb[2] - bb[0]) <= max_w:
            return font, bb
        px -= 2
    font = get_modern_font(size=min_px, bold=bold, style=style, weight=weight)
    return font, dr.textbbox((0, 0), text, font=font)


def _fit_wrapped_block(dr, text, style, max_w, max_lines, max_px, min_px=14, bold=False, weight=None):
    words = str(text or "").split()
    if not words:
        font = get_modern_font(size=max_px, bold=bold, style=style, weight=weight)
        return font, [], max(16, int(max_px * 1.15))

    for px in range(int(max_px), int(min_px) - 1, -2):
        font = get_modern_font(size=px, bold=bold, style=style, weight=weight)
        lines = wrap_text_lines(dr, text, font, max_w, max_lines=max_lines + 4)
        if len(lines) <= max_lines:
            bb = dr.textbbox((0, 0), "Ag", font=font)
            lh = max(int(px * 1.12), (bb[3] - bb[1]) + max(4, int(px * 0.16)))
            return font, lines, lh

    font = get_modern_font(size=min_px, bold=bold, style=style, weight=weight)
    lines = wrap_text_lines(dr, text, font, max_w, max_lines=max_lines + 2)
    bb = dr.textbbox((0, 0), "Ag", font=font)
    lh = max(int(min_px * 1.12), (bb[3] - bb[1]) + max(4, int(min_px * 0.16)))
    return font, lines, lh


def tokenize_with_highlights(text, highlights):
    text = str(text or "")
    if not text.strip():
        return []
    hl_mask = [False] * len(text)
    for phrase in (highlights or []):
        p_clean = " ".join(str(phrase or "").split())
        if not p_clean:
            continue
        escaped = r"\s+".join(re.escape(part) for part in p_clean.split(" "))
        wb_pat = (
            (r"\b" if p_clean[0].isalnum() else "")
            + escaped
            + (r"\b" if p_clean[-1].isalnum() else "")
        )
        matches = list(re.finditer(wb_pat, text, flags=re.IGNORECASE))
        if not matches and wb_pat != escaped:
            matches = list(re.finditer(escaped, text, flags=re.IGNORECASE))
        for m in matches:
            for k in range(m.start(), m.end()):
                hl_mask[k] = True
    return [(m.group(0), any(hl_mask[m.start():m.end()])) for m in re.finditer(r"\S+", text)]


def _compute_dropcap_metrics(dr, tokens, font, line_h, first_dropcap, font_dropcap):
    if not (first_dropcap and font_dropcap is not None and tokens and len(tokens[0][0]) >= 2):
        return None, tokens, 0, 0
    first_word, first_hl = tokens[0]
    drop_char = first_word[0].upper()
    rem_tokens = [(first_word[1:], first_hl)] + tokens[1:]
    db = dr.textbbox((0, 0), drop_char, font=font_dropcap)
    fb = dr.textbbox((0, 0), "Hg", font=font)
    ink_w = max(1, db[2] - db[0])
    ink_h = max(1, db[3] - db[1])
    drop_w = ink_w + max(6, int(line_h * 0.34))
    drop_x_offset = -db[0]
    drop_y_offset = fb[1] - db[1]
    drop_bottom_rel = fb[1] + ink_h + max(2, int(line_h * 0.10))
    drop_lines = max(2, int(math.ceil(drop_bottom_rel / float(max(1, line_h)))))
    return (drop_char, drop_x_offset, drop_y_offset), rem_tokens, drop_w, drop_lines


def layout_paragraph_tokens(dr, tokens, font, max_w, start_x, start_y, line_h, max_y,
                            ink_color, first_dropcap=False, font_dropcap=None):
    if not tokens or start_y + line_h > max_y:
        return start_y, tokens, []

    space_w = max(3, dr.textbbox((0, 0), " ", font=font)[2])
    lines, curr_line, curr_w = [], [], 0
    drop_info, tokens, drop_w, drop_lines = _compute_dropcap_metrics(
        dr, tokens, font, line_h, first_dropcap, font_dropcap
    )

    idx, line_idx = 0, 0
    while idx < len(tokens):
        wd, is_hl = tokens[idx]
        ww = dr.textbbox((0, 0), wd, font=font)[2]
        eff_max_w = max(20, max_w - (drop_w if line_idx < drop_lines else 0))
        needed = ww if not curr_line else (curr_w + space_w + ww)
        if needed > eff_max_w and curr_line:
            lines.append((curr_line, line_idx))
            line_idx += 1
            if start_y + (line_idx + 1) * line_h > max_y:
                break
            curr_line, curr_w = [(wd, is_hl, ww)], ww
            idx += 1
        else:
            curr_line.append((wd, is_hl, ww))
            curr_w = needed
            idx += 1
    else:
        if curr_line and (start_y + (line_idx + 1) * line_h <= max_y):
            lines.append((curr_line, line_idx))
            idx = len(tokens)

    hl_rects = []
    if drop_info is not None and font_dropcap is not None and lines:
        drop_char, dx_off, dy_off = drop_info
        dr.text((start_x + dx_off, start_y + dy_off), drop_char, font=font_dropcap, fill=ink_color)

    ab = dr.textbbox((0, 0), "Ag", font=font)
    hl_top_off = max(0, ab[1] - 2)
    hl_bot_off = min(line_h - 1, ab[3] + 2)
    if hl_bot_off <= hl_top_off:
        hl_top_off, hl_bot_off = 0, max(1, line_h - 2)

    for line_words, l_num in lines:
        ly = start_y + l_num * line_h
        lx = start_x + (drop_w if l_num < drop_lines else 0)
        hl_run_start = hl_run_end = None
        for wd, is_hl, ww in line_words:
            dr.text((lx, ly), wd, font=font, fill=ink_color)
            if is_hl:
                if hl_run_start is None:
                    hl_run_start = max(0, lx - 3)
                hl_run_end = lx + ww + 3
            elif hl_run_start is not None:
                hl_rects.append((hl_run_start, ly + hl_top_off, hl_run_end, ly + hl_bot_off))
                hl_run_start = hl_run_end = None
            lx += ww + space_w
        if hl_run_start is not None:
            hl_rects.append((hl_run_start, ly + hl_top_off, hl_run_end, ly + hl_bot_off))

    return start_y + len(lines) * line_h, (tokens[idx:] if idx < len(tokens) else []), hl_rects


def _measure_body_fit(dr, paragraphs, highlights, font_body, font_drop, body_lh, para_gap,
                      regions, use_dropcap=False):
    if not paragraphs:
        return True, 0

    space_w = max(3, dr.textbbox((0, 0), " ", font=font_body)[2])
    reg_idx = 0
    cur_y = 0
    first_para = True

    for para in paragraphs:
        tokens = tokenize_with_highlights(para, highlights)
        if not tokens:
            continue

        _, tokens, drop_w, drop_lines = _compute_dropcap_metrics(
            dr, tokens, font_body, body_lh, first_para and use_dropcap, font_drop
        )

        while reg_idx < len(regions) and cur_y + body_lh > regions[reg_idx][1]:
            reg_idx += 1
            cur_y = 0
        if reg_idx >= len(regions):
            return False, 0

        idx = 0
        line_in_para = 0
        curr_w = 0
        has_word = False

        while idx < len(tokens):
            max_w, avail_h = regions[reg_idx]
            if cur_y + body_lh > avail_h:
                reg_idx += 1
                cur_y = 0
                curr_w = 0
                has_word = False
                if reg_idx >= len(regions):
                    return False, 0
                continue

            wd = tokens[idx][0]
            ww = dr.textbbox((0, 0), wd, font=font_body)[2]
            eff_max_w = max(20, max_w - (drop_w if (first_para and line_in_para < drop_lines) else 0))
            needed = ww if not has_word else (curr_w + space_w + ww)
            if needed > eff_max_w and has_word:
                cur_y += body_lh
                line_in_para += 1
                curr_w = 0
                has_word = False
            else:
                curr_w = needed
                has_word = True
                idx += 1

        if has_word:
            if cur_y + body_lh > regions[reg_idx][1]:
                reg_idx += 1
                cur_y = 0
                if reg_idx >= len(regions):
                    return False, 0
            cur_y += body_lh

        first_para = False
        cur_y += para_gap

    return True, cur_y


def _select_best_body_font(dr, paragraphs, highlights, regions, s, style_name,
                           min_px, max_px, use_dropcap=False):
    min_px = max(11, int(min_px))
    max_px = max(min_px, int(max_px))
    for px in range(max_px, min_px - 1, -2):
        f_body = get_modern_font(size=px, style=style_name, weight=400)
        f_drop = get_modern_font(size=max(24, int(px * 2.15)), style="editorial", weight=800) if use_dropcap else None
        lh = max(15, int(px * 1.36))
        pgap = max(7, int(px * 0.52))
        fits, _ = _measure_body_fit(dr, paragraphs, highlights, f_body, f_drop, lh, pgap, regions, use_dropcap=use_dropcap)
        if fits:
            return f_body, f_drop, lh, pgap, True

    f_body = get_modern_font(size=min_px, style=style_name, weight=400)
    f_drop = get_modern_font(size=max(22, int(min_px * 2.05)), style="editorial", weight=800) if use_dropcap else None
    return f_body, f_drop, max(14, int(min_px * 1.30)), max(6, int(min_px * 0.48)), False


def _build_vintage_newspaper_card(card_w, card_h, sc, asset_catalog):
    s = max(0.50, min(card_w / 1480.0, card_h / 940.0))
    paper_base = np.full((card_h, card_w, 3), (210, 228, 236), dtype=np.uint8)
    rng = np.random.default_rng(abs(hash((sc.get("publication", ""), sc.get("date", ""), card_w))) % (2**31))
    grain = cv2.resize(rng.normal(0.0, 5.5, (card_h // 2, card_w // 2)).astype(np.float32), (card_w, card_h), interpolation=cv2.INTER_LINEAR)
    paper_f = paper_base.astype(np.float32) + grain[:, :, None]

    yg, xg = np.mgrid[0:card_h, 0:card_w].astype(np.float32)
    edge_dist = np.minimum(
        np.minimum(xg / max(1.0, card_w * 0.14), (card_w - 1 - xg) / max(1.0, card_w * 0.14)),
        np.minimum(yg / max(1.0, card_h * 0.14), (card_h - 1 - yg) / max(1.0, card_h * 0.14)),
    )
    paper_f *= (0.89 + 0.11 * np.clip(edge_dist, 0.0, 1.0))[:, :, None]
    paper_f[max(0, card_h // 2 - 2):min(card_h, card_h // 2 + 2), :] *= 0.94
    paper_bgr = np.clip(paper_f, 0, 255).astype(np.uint8)

    pil_bg = PIL_Image.fromarray(cv2.cvtColor(paper_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    dr = ImageDraw.Draw(pil_bg)

    ink, ink_muted = (26, 24, 21, 255), (78, 72, 64, 255)
    rule_dark, rule_light = (40, 36, 32, 235), (110, 102, 90, 190)
    pad_x, pad_y = max(24, int(46 * s)), max(20, int(28 * s))
    inner_w = card_w - pad_x * 2

    pub = str(sc.get("publication", "THE DAILY CHRONICLE")).strip()
    font_mast, mast_bb = _fit_single_line_font(dr, pub, "blackletter", inner_w, int(58 * s), min_px=int(24 * s))

    issue = str(sc.get("issue", "SPECIAL ARCHIVE EDITION")).upper()
    date_str = str(sc.get("date", "LONDON - 1978")).upper()
    price_str = str(sc.get("price", "PRICE 15P")).upper()

    meta_px = max(11, int(16 * s))
    font_meta = get_modern_font(size=meta_px, bold=True)
    while meta_px > 9:
        font_meta = get_modern_font(size=meta_px, bold=True)
        w_iss = dr.textbbox((0, 0), issue, font=font_meta)[2]
        w_dat = dr.textbbox((0, 0), date_str, font=font_meta)[2]
        w_prc = dr.textbbox((0, 0), price_str, font=font_meta)[2]
        if (w_iss + w_dat + w_prc + int(36 * s)) <= inner_w and max(w_iss, w_prc) + w_dat * 0.5 + int(16 * s) <= inner_w * 0.5:
            break
        meta_px -= 1

    font_head, head_lines, h_lh = _fit_wrapped_block(
        dr, str(sc.get("headline", "BREAKING MUSIC NEWS")).upper(), "editorial",
        inner_w, max_lines=2, max_px=max(22, int(48 * s)), min_px=max(18, int(30 * s)), weight=800,
    )
    subhead = str(sc.get("subhead", "")).strip()
    font_sub, sub_lines, s_lh = (
        _fit_wrapped_block(dr, subhead, "serif_modern", int(inner_w * 0.94), max_lines=2, max_px=max(14, int(23 * s)), min_px=max(12, int(16 * s)), weight=500)
        if subhead else (None, [], 0)
    )
    byline_str = str(sc.get("byline", "BY STAFF MUSIC CORRESPONDENT")).upper()
    font_by, by_bb = _fit_single_line_font(dr, byline_str, None, inner_w, max(11, int(15 * s)), min_px=10, bold=True)
    font_cap = get_modern_font(size=max(11, int(15 * s)), style="serif_body")

    dr.rectangle([int(14 * s), int(14 * s), card_w - int(15 * s), card_h - int(15 * s)], outline=rule_light, width=1)
    cur_y = pad_y
    mast_w = mast_bb[2] - mast_bb[0]
    dr.text(((card_w - mast_w) // 2 - mast_bb[0], cur_y - mast_bb[1]), pub, font=font_mast, fill=ink)
    cur_y += max(28, (mast_bb[3] - mast_bb[1]) + max(8, int(12 * s)))

    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=rule_dark, width=2)
    cur_y += max(5, int(7 * s))
    meta_bb = dr.textbbox((0, 0), "Ag", font=font_meta)
    dr.text((pad_x, cur_y), issue, font=font_meta, fill=ink_muted)
    dr.text(((card_w - dr.textbbox((0, 0), date_str, font=font_meta)[2]) // 2, cur_y), date_str, font=font_meta, fill=ink)
    dr.text((card_w - pad_x - dr.textbbox((0, 0), price_str, font=font_meta)[2], cur_y), price_str, font=font_meta, fill=ink_muted)
    cur_y += max(16, meta_bb[3] + max(4, int(6 * s)))
    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=rule_dark, width=1)
    cur_y += max(8, int(12 * s))

    for hl in head_lines:
        dr.text(((card_w - dr.textbbox((0, 0), hl, font=font_head)[2]) // 2, cur_y), hl, font=font_head, fill=ink)
        cur_y += h_lh
    cur_y += max(3, int(5 * s))

    if sub_lines and font_sub is not None:
        for sl in sub_lines:
            dr.text(((card_w - dr.textbbox((0, 0), sl, font=font_sub)[2]) // 2, cur_y), sl, font=font_sub, fill=ink_muted)
            cur_y += s_lh
        cur_y += max(5, int(7 * s))

    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=rule_light, width=1)
    cur_y += max(4, int(6 * s))
    dr.text((pad_x, cur_y), byline_str, font=font_by, fill=ink_muted)
    cur_y += max(16, by_bb[3] + max(4, int(6 * s)))
    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=rule_dark, width=2)
    cur_y += max(12, int(16 * s))

    col_gap = max(22, int(38 * s))
    col_w = (inner_w - col_gap) // 2
    col1_x, col2_x = pad_x, pad_x + col_w + col_gap
    body_bottom = card_h - max(22, int(34 * s))
    avail_h = max(80, body_bottom - cur_y)
    dr.line([pad_x + col_w + col_gap // 2, cur_y, pad_x + col_w + col_gap // 2, body_bottom], fill=rule_light, width=1)

    paragraphs = [p.strip() for p in str(sc.get("body", "")).strip().split("\n") if p.strip()]
    highlights = sc.get("highlights", [])
    img_ref = _pick_first_image(sc)

    raw_cap = str(sc.get("photo_caption", "ARCHIVAL PRESS WIRE PHOTOGRAPH")).strip()
    cap_lines = wrap_text_lines(dr, raw_cap.upper(), font_cap, col_w, max_lines=2) if raw_cap else []
    cap_lh = max(15, int(20 * s))
    cap_top_gap = max(6, int(8 * s))
    cap_bot_gap = max(8, int(10 * s))
    cap_block_h = (cap_top_gap + len(cap_lines) * cap_lh + cap_bot_gap) if cap_lines else cap_top_gap

    col2_y = cur_y
    pic_placed = False
    if img_ref is not None:
        try:
            raw_photo = asset_catalog.load_image(img_ref)
            f_test = get_modern_font(size=max(14, int(21 * s)), style="serif_body")
            d_test = get_modern_font(size=max(26, int(45 * s)), style="editorial", weight=800)
            fits_col1_only, _ = _measure_body_fit(
                dr, paragraphs, highlights, f_test, d_test, max(18, int(21 * s * 1.36)), max(8, int(11 * s)),
                [(col_w, avail_h)], use_dropcap=True,
            )

            if fits_col1_only:
                pic_h = max(int(avail_h * 0.45), avail_h - cap_block_h)
                regions = [(col_w, avail_h)]
                font_body, font_drop, body_lh, para_gap, _ = _select_best_body_font(
                    dr, paragraphs, highlights, regions, s, "serif_body", int(20 * s), int(38 * s), use_dropcap=True
                )
            else:
                pic_h = min(int(avail_h * 0.50), int(col_w * 0.62))
                col2_rem_h = max(0, avail_h - pic_h - cap_block_h)
                regions = [(col_w, avail_h), (col_w, col2_rem_h)] if col2_rem_h > int(36 * s) else [(col_w, avail_h)]
                font_body, font_drop, body_lh, para_gap, fits_ok = _select_best_body_font(
                    dr, paragraphs, highlights, regions, s, "serif_body", int(13 * s), int(30 * s), use_dropcap=True
                )
                if not fits_ok:
                    # Shrink photo slightly so long articles never truncate
                    pic_h = min(int(avail_h * 0.36), int(col_w * 0.48))
                    col2_rem_h = max(0, avail_h - pic_h - cap_block_h)
                    regions = [(col_w, avail_h), (col_w, col2_rem_h)] if col2_rem_h > int(24 * s) else [(col_w, avail_h)]
                    font_body, font_drop, body_lh, para_gap, _ = _select_best_body_font(
                        dr, paragraphs, highlights, regions, s, "serif_body", int(11 * s), int(26 * s), use_dropcap=True
                    )

            fitted = fit_image(raw_photo, col_w, pic_h, mode="cover")
            gray_p = cv2.cvtColor(cv2.cvtColor(fitted, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            warm_p = np.clip(cv2.addWeighted(fitted, 0.24, gray_p, 0.76, 0).astype(np.float32) * np.array([0.88, 0.96, 1.02]), 0, 255).astype(np.uint8)
            pil_bg.paste(PIL_Image.fromarray(cv2.cvtColor(warm_p, cv2.COLOR_BGR2RGB)).convert("RGBA"), (col2_x, col2_y))
            dr.rectangle([col2_x, col2_y, col2_x + col_w - 1, col2_y + pic_h - 1], outline=rule_dark, width=2)
            col2_y += pic_h + cap_top_gap
            for cl in cap_lines:
                dr.text((col2_x, col2_y), cl, font=font_cap, fill=ink_muted)
                col2_y += cap_lh
            if cap_lines:
                col2_y += cap_bot_gap
            pic_placed = True
        except Exception:
            pic_placed = False

    if not pic_placed:
        regions = [(col_w, avail_h), (col_w, avail_h)]
        font_body, font_drop, body_lh, para_gap, _ = _select_best_body_font(
            dr, paragraphs, highlights, regions, s, "serif_body", int(12 * s), int(36 * s), use_dropcap=True
        )

    all_hl_rects, overflow_tokens, col1_y, first_para = [], [], cur_y, True
    for para in paragraphs:
        tokens = tokenize_with_highlights(para, highlights)
        if col1_y + body_lh <= body_bottom and not overflow_tokens:
            col1_y, rem_tokens, rects = layout_paragraph_tokens(
                dr, tokens, font_body, col_w, col1_x, col1_y, body_lh, body_bottom,
                ink, first_dropcap=first_para, font_dropcap=font_drop,
            )
            all_hl_rects.extend(rects)
            first_para = False
            col1_y += para_gap
            if rem_tokens:
                overflow_tokens.append(rem_tokens)
        else:
            overflow_tokens.append(tokens)

    for rem_tokens in overflow_tokens:
        if col2_y + body_lh > body_bottom:
            break
        col2_y, _, rects = layout_paragraph_tokens(dr, rem_tokens, font_body, col_w, col2_x, col2_y, body_lh, body_bottom, ink)
        all_hl_rects.extend(rects)
        col2_y += para_gap

    return cv2.cvtColor(np.array(pil_bg.convert("RGB")), cv2.COLOR_RGB2BGR), all_hl_rects


def _build_online_newspaper_card(card_w, card_h, sc, asset_catalog):
    s = max(0.50, min(card_w / 1480.0, card_h / 940.0))
    pil_bg = PIL_Image.new("RGBA", (card_w, card_h), (250, 250, 252, 255))
    dr = ImageDraw.Draw(pil_bg)

    ink, ink_muted = (18, 20, 24, 255), (96, 102, 114, 255)
    accent_red, border_col = (186, 26, 36, 255), (224, 226, 232, 255)

    bar_h = max(24, int(36 * s))
    dr.rectangle([0, 0, card_w, bar_h], fill=(238, 240, 244, 255))
    dr.line([0, bar_h, card_w, bar_h], fill=border_col, width=1)
    dot_r, dot_y = max(3, int(5 * s)), bar_h // 2
    for d_i, d_col in enumerate(((230, 88, 82, 255), (235, 185, 65, 255), (76, 188, 92, 255))):
        dx = max(14, int(22 * s)) + d_i * max(12, int(18 * s))
        dr.ellipse([dx - dot_r, dot_y - dot_r, dx + dot_r, dot_y + dot_r], fill=d_col)

    font_url = get_modern_font(size=max(10, int(13 * s)), bold=False)
    font_tag = get_modern_font(size=max(10, int(13 * s)), bold=True)
    font_meta = get_modern_font(size=max(11, int(14 * s)), bold=True)
    font_cap = get_modern_font(size=max(10, int(15 * s)), bold=False)

    pad_x = max(28, int(50 * s))
    inner_w = card_w - pad_x * 2

    domain = str(sc.get("domain", "NEWS ARCHIVE  -  VERIFIED REPORT")).upper()
    domain_max_w = max(80, card_w - max(80, int(140 * s)))
    font_url, url_bb = _fit_single_line_font(dr, domain, None, domain_max_w, max(10, int(13 * s)), min_px=9, bold=False)
    dr.text(((card_w - (url_bb[2] - url_bb[0])) // 2, max(4, (bar_h - (url_bb[3] - url_bb[1])) // 2 - url_bb[1])), domain, font=font_url, fill=ink_muted)

    cur_y = bar_h + max(14, int(20 * s))
    pub = str(sc.get("publication", "DIGITAL NEWS")).upper()
    tag_txt = str(sc.get("issue", "SPECIAL REPORT")).upper()
    date_str = str(sc.get("date", "PUBLISHED ONLINE")).upper()

    date_w = dr.textbbox((0, 0), date_str, font=font_meta)[2]
    bw = dr.textbbox((0, 0), tag_txt, font=font_tag)[2] + max(14, int(20 * s))
    bh = max(20, int(26 * s))
    pub_max_w = max(80, inner_w - bw - date_w - max(28, int(44 * s)))
    font_pub, pub_bb = _fit_single_line_font(dr, pub, "editorial", pub_max_w, max(16, int(28 * s)), min_px=13, weight=800)

    dr.text((pad_x, cur_y), pub, font=font_pub, fill=ink)
    badge_x = pad_x + (pub_bb[2] - pub_bb[0]) + max(12, int(20 * s))
    dr.rounded_rectangle([badge_x, cur_y + 3, badge_x + bw, cur_y + 3 + bh], radius=3, fill=accent_red)
    tag_bb = dr.textbbox((0, 0), tag_txt, font=font_tag)
    dr.text((badge_x + max(7, int(10 * s)), cur_y + 3 + max(2, (bh - (tag_bb[3] - tag_bb[1])) // 2 - tag_bb[1])), tag_txt, font=font_tag, fill=(255, 255, 255, 255))
    dr.text((card_w - pad_x - date_w, cur_y + max(4, int(8 * s))), date_str, font=font_meta, fill=ink_muted)

    cur_y += max(28, pub_bb[3] + max(8, int(12 * s)))
    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=ink, width=2)
    cur_y += max(10, int(14 * s))

    font_head, head_lines, h_lh = _fit_wrapped_block(
        dr, str(sc.get("headline", "BREAKING REPORT")).strip(), "editorial",
        inner_w, max_lines=2, max_px=max(22, int(44 * s)), min_px=max(18, int(28 * s)), weight=800,
    )
    for hl in head_lines:
        dr.text((pad_x, cur_y), hl, font=font_head, fill=ink)
        cur_y += h_lh
    cur_y += max(4, int(6 * s))

    subhead = str(sc.get("subhead", "")).strip()
    if subhead:
        font_sub, sub_lines, s_lh = _fit_wrapped_block(
            dr, subhead, "serif_modern", int(inner_w * 0.94), max_lines=2, max_px=max(14, int(21 * s)), min_px=max(12, int(15 * s)), weight=400,
        )
        for sl in sub_lines:
            dr.text((pad_x, cur_y), sl, font=font_sub, fill=ink_muted)
            cur_y += s_lh
        cur_y += max(6, int(8 * s))

    byline_str = str(sc.get("byline", "BY MUSIC DESK")).upper()
    font_by, by_bb = _fit_single_line_font(dr, byline_str, None, inner_w, max(11, int(14 * s)), min_px=10, bold=True)
    dr.text((pad_x, cur_y), byline_str, font=font_by, fill=accent_red)
    cur_y += max(18, by_bb[3] + max(6, int(8 * s)))
    dr.line([pad_x, cur_y, card_w - pad_x, cur_y], fill=border_col, width=1)
    cur_y += max(12, int(16 * s))

    body_bottom = card_h - max(20, int(30 * s))
    avail_h = max(80, body_bottom - cur_y)
    img_ref = _pick_first_image(sc)
    text_w = inner_w

    side_x = side_w = side_rem_h = 0
    side_rem_y = cur_y
    if img_ref is not None:
        text_w = int(inner_w * 0.54)
        side_x = pad_x + text_w + max(22, int(36 * s))
        side_w = card_w - pad_x - side_x
        raw_cap = str(sc.get("photo_caption", "ARCHIVAL REPORT IMAGE")).strip()
        cap_lines = wrap_text_lines(dr, raw_cap, font_cap, side_w, max_lines=2) if raw_cap else []
        cap_lh = max(15, int(20 * s))
        cap_top_gap = max(6, int(8 * s))
        cap_bot_gap = max(8, int(10 * s))
        cap_block_h = (cap_top_gap + len(cap_lines) * cap_lh + cap_bot_gap) if cap_lines else cap_top_gap
        try:
            raw_photo = asset_catalog.load_image(img_ref)
            ih0, iw0 = raw_photo.shape[:2]
            nat_h = int(round(side_w * (ih0 / float(max(1, iw0)))))
            max_pic_h = max(int(avail_h * 0.40), avail_h - cap_block_h)
            min_pic_h = min(max_pic_h, max(int(side_w * 0.56), int(avail_h * 0.45)))
            pic_h = int(np.clip(nat_h, min_pic_h, max_pic_h))
            fitted = fit_image(raw_photo, side_w, pic_h, mode="cover")
            pil_bg.paste(PIL_Image.fromarray(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)).convert("RGBA"), (side_x, cur_y))
            dr.rectangle([side_x, cur_y, side_x + side_w - 1, cur_y + pic_h - 1], outline=border_col, width=1)
            cap_y = cur_y + pic_h + cap_top_gap
            for cl in cap_lines:
                dr.text((side_x, cap_y), cl, font=font_cap, fill=ink_muted)
                cap_y += cap_lh
            if cap_lines:
                cap_y += cap_bot_gap
            side_rem_y = cap_y
            side_rem_h = max(0, body_bottom - side_rem_y)
        except Exception:
            text_w = inner_w
            side_rem_h = 0

    paragraphs = [p.strip() for p in str(sc.get("body", "")).strip().split("\n") if p.strip()]
    highlights = sc.get("highlights", [])

    regions = [(text_w, avail_h)]
    if text_w < inner_w and side_rem_h > int(48 * s):
        regions.append((side_w, side_rem_h))

    font_body, _, body_lh, para_gap, _ = _select_best_body_font(
        dr, paragraphs, highlights, regions, s, "serif_modern",
        min_px=int(13 * s), max_px=int(36 * s), use_dropcap=False,
    )

    all_hl_rects, overflow_tokens, text_y = [], [], cur_y
    for para in paragraphs:
        tokens = tokenize_with_highlights(para, highlights)
        if text_y + body_lh <= body_bottom and not overflow_tokens:
            text_y, rem_tokens, rects = layout_paragraph_tokens(
                dr, tokens, font_body, text_w, pad_x, text_y, body_lh, body_bottom, ink
            )
            all_hl_rects.extend(rects)
            text_y += para_gap
            if rem_tokens:
                overflow_tokens.append(rem_tokens)
        else:
            overflow_tokens.append(tokens)

    if overflow_tokens and text_w < inner_w and side_rem_h > body_lh:
        for rem_tokens in overflow_tokens:
            if side_rem_y + body_lh > body_bottom:
                break
            side_rem_y, _, rects = layout_paragraph_tokens(
                dr, rem_tokens, font_body, side_w, side_x, side_rem_y, body_lh, body_bottom, ink
            )
            all_hl_rects.extend(rects)
            side_rem_y += para_gap

    dr.rectangle([0, 0, card_w - 1, card_h - 1], outline=(190, 194, 202, 255), width=1)
    return cv2.cvtColor(np.array(pil_bg.convert("RGB")), cv2.COLOR_RGB2BGR), all_hl_rects


def apply_yellow_highlighter_sweep(card_bgr, hl_rects, sweep_prog):
    if not hl_rects or sweep_prog <= 0.001:
        return card_bgr

    out = card_bgr.copy()
    widths = [max(1, r[2] - r[0]) for r in hl_rects]
    target_px = float(np.clip(sweep_prog, 0.0, 1.0)) * sum(widths)
    bgr_mult = np.array([0.19, 0.96, 1.00], dtype=np.float32)

    acc = 0.0
    for (x1, y1, x2, y2), rw in zip(hl_rects, widths):
        if acc >= target_px:
            break
        cur_x2 = x1 + max(1, int(round(rw * min(1.0, (target_px - acc) / float(rw)))))
        ry1, ry2, rx1, rx2 = max(0, y1), min(out.shape[0], y2), max(0, x1), min(out.shape[1], cur_x2)
        if ry2 > ry1 and rx2 > rx1:
            out[ry1:ry2, rx1:rx2] = np.clip(out[ry1:ry2, rx1:rx2].astype(np.float32) * bgr_mult, 0, 255).astype(np.uint8)
        acc += rw
    return out


def render_newspaper_scene(canvas, asset_catalog, sc, t_sec, prog):
    w, h = canvas.shape[1], canvas.shape[0]
    sc_dur = sc.get("duration", 6.0)
    t_rel = prog * sc_dur
    init_ambient_canvas(canvas, asset_catalog, sc, t_rel)

    raw_style = str(sc.get("style", "vintage")).strip().lower()
    style = "online" if raw_style in ("online", "digital", "modern", "web") else "vintage"
    card_w, card_h = int(w * 0.82), int(h * 0.89)
    img_ref = _pick_first_image(sc)

    cache_key = (
        "newspaper_v3", w, h, style,
        str(sc.get("publication", "")), str(sc.get("date", "")), str(sc.get("issue", "")),
        str(sc.get("price", "")), str(sc.get("domain", "")), str(sc.get("photo_caption", "")),
        str(sc.get("headline", "")), str(sc.get("subhead", "")), str(sc.get("byline", "")),
        str(sc.get("body", "")), tuple(sc.get("highlights") or ()), str(img_ref),
    )

    cached = _NEWSPAPER_CACHE.get(cache_key)
    if cached is None and PIL_AVAILABLE:
        cached = (
            _build_online_newspaper_card(card_w, card_h, sc, asset_catalog)
            if style == "online"
            else _build_vintage_newspaper_card(card_w, card_h, sc, asset_catalog)
        )
        cache_put(_NEWSPAPER_CACHE, cache_key, cached, max_size=48)

    if cached is None:
        return

    base_card, hl_rects = cached
    slide_dur = min(0.82, sc_dur * 0.25)
    if t_rel < slide_dur:
        slide_p, scale_z = ease_out_back(t_rel / max(1e-4, slide_dur), s=1.15), 1.0
    else:
        slide_p = 1.0
        scale_z = 1.0 + 0.018 * ((t_rel - slide_dur) / max(0.01, sc_dur - slide_dur))

    hl_start = slide_dur * 0.80
    hl_dur = max(1.1, min(2.6, (sc_dur - hl_start) * 0.58))
    hl_prog = ease_in_out_cubic(np.clip((t_rel - hl_start) / max(1e-4, hl_dur), 0.0, 1.0))
    card_lit = apply_yellow_highlighter_sweep(base_card, hl_rects, hl_prog)

    if scale_z > 1.0005:
        M = cv2.getRotationMatrix2D((card_w * 0.5, card_h * 0.5), 0.0, scale_z)
        card_lit = cv2.warpAffine(card_lit, M, (card_w, card_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    cur_y = int(round((h + 45) + (((h - card_h) // 2) - (h + 45)) * slide_p))
    blit_panel_clipped(canvas, card_lit, (w - card_w) // 2, cur_y, draw_shadow=True, blur_radius=44, opacity=0.76, offset_y=16)
