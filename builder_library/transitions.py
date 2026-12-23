"""
Cinema transition engine supporting 24 transitions including zoom_blackout,
film_burn (35mm light leak), iris_wipe, rgb_glitch, shutter_cut, and wipes.
"""

import math

import cv2
import numpy as np

from .visual_core import COLOR_WHITE, TransitionType, ease_cosine, ease_out_cubic


def _dip_transition(prev_frame, curr_frame, p_clamped, target_val=0.0):
    if p_clamped < 0.5:
        sub = p_clamped / 0.5
        amt = float(0.5 * (1.0 + math.cos(math.pi * sub)))
        if target_val == 0.0:
            return np.clip(prev_frame.astype(np.float32) * amt, 0, 255).astype(np.uint8)
        return np.clip(
            prev_frame.astype(np.float32) * amt + float(target_val) * (1.0 - amt),
            0, 255,
        ).astype(np.uint8)

    sub = (p_clamped - 0.5) / 0.5
    amt = float(0.5 * (1.0 - math.cos(math.pi * sub)))
    if target_val == 0.0:
        return np.clip(curr_frame.astype(np.float32) * amt, 0, 255).astype(np.uint8)
    return np.clip(
        curr_frame.astype(np.float32) * amt + float(target_val) * (1.0 - amt),
        0, 255,
    ).astype(np.uint8)


def _shift_horizontal(prev_frame, curr_frame, shift, w, blur_k=0):
    canvas = np.zeros_like(curr_frame)
    shift = int(np.clip(shift, -w, w))
    if shift >= 0:
        if shift < w:
            canvas[:, :w - shift] = prev_frame[:, shift:]
        if shift > 0:
            canvas[:, w - shift:] = curr_frame[:, :shift]
    else:
        s = -shift
        if s < w:
            canvas[:, s:] = prev_frame[:, :w - s]
        if s > 0:
            canvas[:, :s] = curr_frame[:, w - s:]
    return cv2.GaussianBlur(canvas, (blur_k, 1), 0) if blur_k > 1 else canvas


def _shift_vertical(prev_frame, curr_frame, shift_y, h, blur_k=0):
    canvas = np.zeros_like(curr_frame)
    shift_y = int(np.clip(shift_y, -h, h))
    if shift_y >= 0:
        if shift_y < h:
            canvas[:h - shift_y, :] = prev_frame[shift_y:, :]
        if shift_y > 0:
            canvas[h - shift_y:, :] = curr_frame[:shift_y, :]
    else:
        s = -shift_y
        if s < h:
            canvas[s:, :] = prev_frame[:h - s, :]
        if s > 0:
            canvas[:s] = curr_frame[h - s:, :]
    return cv2.GaussianBlur(canvas, (1, blur_k), 0) if blur_k > 1 else canvas


def _slide_vertical(prev_frame, curr_frame, p_clamped, eased, h, upward=True):
    canvas = np.clip(prev_frame.astype(np.float32) * (1.0 - 0.35 * eased), 0, 255).astype(np.uint8)
    if upward:
        sy = int(round((1.0 - ease_out_cubic(p_clamped)) * h))
        if sy < h:
            canvas[sy:, :] = curr_frame[:h - sy, :]
    else:
        sy = int(round(ease_out_cubic(p_clamped) * h))
        if sy > 0:
            canvas[:sy, :] = curr_frame[h - sy:, :]
    return canvas


def apply_scene_transition(prev_frame, curr_frame, p, ttype=TransitionType.CROSSFADE):
    if prev_frame is None or ttype == TransitionType.CUT:
        return curr_frame

    h, w = curr_frame.shape[:2]
    p_clamped = float(np.clip(p, 0.0, 1.0))
    eased = p_clamped * p_clamped * (3.0 - 2.0 * p_clamped)

    if ttype == TransitionType.ZOOM_BLACKOUT:
        if p_clamped < 0.52:
            sub = p_clamped / 0.52
            z = 1.0 + 0.55 * (sub ** 1.4)
            fade = max(0.0, 1.0 - (sub ** 1.8))
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, z)
            zoomed = cv2.warpAffine(prev_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            return cv2.convertScaleAbs(zoomed, alpha=fade, beta=0)
        if p_clamped < 0.62:
            return np.zeros_like(curr_frame)
        sub = (p_clamped - 0.62) / 0.38
        z = 1.08 - 0.08 * ease_out_cubic(sub)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, z)
        zoomed_c = cv2.warpAffine(curr_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.convertScaleAbs(zoomed_c, alpha=ease_cosine(sub), beta=0)

    if ttype == TransitionType.FILM_BURN:
        alpha = ease_cosine(p_clamped)
        base = cv2.addWeighted(prev_frame, 1.0 - alpha, curr_frame, alpha, 0)
        flare = math.sin(math.pi * p_clamped) ** 1.25
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        wave = np.clip(1.0 - np.abs(xs - (1.0 - p_clamped)) * 1.35, 0.25, 1.0) * flare
        burn_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        burn_bgr[:, :, 0] = np.clip(wave * 75.0, 0, 255).astype(np.uint8)
        burn_bgr[:, :, 1] = np.clip(wave * 175.0, 0, 255).astype(np.uint8)
        burn_bgr[:, :, 2] = np.clip(wave * 255.0, 0, 255).astype(np.uint8)
        return cv2.add(base, burn_bgr)

    if ttype == TransitionType.IRIS_WIPE:
        max_r = math.hypot(w * 0.5, h * 0.5) + 3.0
        mask = np.zeros((h, w), dtype=np.uint8)
        if p_clamped < 0.5:
            r = max(1, int(round(max_r * (1.0 - ease_out_cubic(p_clamped / 0.5)))))
            cv2.circle(mask, (w // 2, h // 2), r, 255, -1, cv2.LINE_AA)
            out = np.where(mask[:, :, None] > 128, prev_frame, 0).astype(np.uint8)
            cv2.circle(out, (w // 2, h // 2), r, COLOR_WHITE, 2, cv2.LINE_AA)
            return out
        r = max(1, int(round(max_r * ease_out_cubic((p_clamped - 0.5) / 0.5))))
        cv2.circle(mask, (w // 2, h // 2), r, 255, -1, cv2.LINE_AA)
        out = np.where(mask[:, :, None] > 128, curr_frame, 0).astype(np.uint8)
        cv2.circle(out, (w // 2, h // 2), r, COLOR_WHITE, 2, cv2.LINE_AA)
        return out

    if ttype == TransitionType.FLASH:
        alpha = ease_cosine(p_clamped)
        base = cv2.addWeighted(prev_frame, 1.0 - alpha, curr_frame, alpha, 0)
        fi = math.sin(math.pi * p_clamped) ** 1.3
        return cv2.addWeighted(base, 1.0 - (0.85 * fi), np.full_like(base, 255), 0.85 * fi, 0)

    if ttype in (TransitionType.DIP_BLACK, TransitionType.FADE_BLACK):
        return _dip_transition(prev_frame, curr_frame, p_clamped, target_val=0.0)
    if ttype in (TransitionType.DIP_WHITE, TransitionType.FADE_WHITE):
        return _dip_transition(prev_frame, curr_frame, p_clamped, target_val=255.0)

    if ttype == TransitionType.WIPE_LEFT:
        sx = int(round((1.0 - ease_out_cubic(p_clamped)) * w))
        canvas = curr_frame.copy()
        if sx > 0:
            canvas[:, :sx] = prev_frame[:, :sx]
            cv2.line(canvas, (sx, 0), (sx, h), COLOR_WHITE, 2, cv2.LINE_AA)
        return canvas

    if ttype == TransitionType.WIPE_RIGHT:
        sx = int(round(ease_out_cubic(p_clamped) * w))
        canvas = prev_frame.copy()
        if sx > 0:
            canvas[:, :sx] = curr_frame[:, :sx]
            cv2.line(canvas, (sx, 0), (sx, h), COLOR_WHITE, 2, cv2.LINE_AA)
        return canvas

    if ttype == TransitionType.DIAGONAL_WIPE:
        canvas = prev_frame.copy()
        yc, xc = np.mgrid[0:h, 0:w]
        dm = (xc / float(w) + yc / float(h)) * 0.5
        th = ease_out_cubic(p_clamped)
        canvas[dm <= th] = curr_frame[dm <= th]
        canvas[np.abs(dm - th) < 0.006] = COLOR_WHITE
        return canvas

    if ttype == TransitionType.BARN_DOORS:
        gap = int(round(ease_out_cubic(p_clamped) * (w // 2)))
        canvas = curr_frame.copy()
        if gap < w // 2:
            canvas[:, :w // 2 - gap] = prev_frame[:, gap:w // 2]
            canvas[:, w // 2 + gap:] = prev_frame[:, w // 2:w - gap]
            cv2.line(canvas, (w // 2 - gap, 0), (w // 2 - gap, h), COLOR_WHITE, 1, cv2.LINE_AA)
            cv2.line(canvas, (w // 2 + gap, 0), (w // 2 + gap, h), COLOR_WHITE, 1, cv2.LINE_AA)
        return canvas

    if ttype == TransitionType.SHUTTER_CUT:
        if p_clamped < 0.35:
            return np.clip(prev_frame.astype(np.float32) * (1.0 - p_clamped / 0.35), 0, 255).astype(np.uint8)
        if p_clamped < 0.55:
            return np.full_like(curr_frame, 255)
        return np.clip(curr_frame.astype(np.float32) * ((p_clamped - 0.55) / 0.45), 0, 255).astype(np.uint8)

    if ttype == TransitionType.RGB_GLITCH:
        canvas = curr_frame.copy()
        intensity = math.sin(math.pi * p_clamped)
        shift = int(24 * intensity)
        if shift > 0:
            b, g, r = cv2.split(curr_frame)
            canvas = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
            for k in range(3):
                by = int((h * (0.2 + 0.3 * k) + p_clamped * 100) % (h - 20))
                bh = int(8 + 10 * intensity)
                canvas[by:by + bh, :] = np.roll(canvas[by:by + bh, :], int(shift * 1.5), axis=1)
        return cv2.addWeighted(prev_frame, 1.0 - p_clamped, canvas, p_clamped, 0)

    if ttype == TransitionType.ZOOM_OUT_PUNCH:
        alpha = ease_cosine(p_clamped)
        w_prev = cv2.warpAffine(prev_frame, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, 1.0 + 0.25 * p_clamped), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        w_curr = cv2.warpAffine(curr_frame, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, 0.88 + 0.12 * p_clamped), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.addWeighted(w_prev, 1.0 - alpha, w_curr, alpha, 0)

    if ttype in (TransitionType.WHIP_UP, TransitionType.WHIP_DOWN):
        bk = max(1, int(17 * math.sin(math.pi * p_clamped))) | 1
        return _shift_vertical(prev_frame, curr_frame, (1 if ttype == TransitionType.WHIP_UP else -1) * int(round(eased * h)), h, blur_k=bk)

    if ttype in (TransitionType.WHIP_LEFT, TransitionType.WHIP_RIGHT):
        bk = max(1, int(15 * math.sin(math.pi * p_clamped))) | 1
        return _shift_horizontal(prev_frame, curr_frame, (1 if ttype == TransitionType.WHIP_LEFT else -1) * int(round(eased * w)), w, blur_k=bk)

    if ttype in (TransitionType.PUSH_LEFT, TransitionType.PUSH_RIGHT):
        return _shift_horizontal(prev_frame, curr_frame, (1 if ttype == TransitionType.PUSH_LEFT else -1) * int(round(ease_out_cubic(p_clamped) * w)), w, blur_k=0)

    if ttype in (TransitionType.SLIDE_UP, TransitionType.SLIDE_DOWN):
        return _slide_vertical(prev_frame, curr_frame, p_clamped, eased, h, upward=(ttype == TransitionType.SLIDE_UP))

    if ttype == TransitionType.ZOOM_PUNCH:
        alpha = ease_cosine(p_clamped)
        warped_cur = cv2.warpAffine(curr_frame, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, 1.0 + 0.16 * (1.0 - p_clamped)), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.addWeighted(prev_frame, 1.0 - alpha, warped_cur, alpha, 0)

    alpha = ease_cosine(p_clamped)
    return cv2.addWeighted(prev_frame, 1.0 - alpha, curr_frame, alpha, 0)
