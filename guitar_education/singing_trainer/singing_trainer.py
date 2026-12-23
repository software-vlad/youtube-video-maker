# #!/usr/bin/env python3
# """
# SINGING_TRAINER.PY — Interactive OpenCV Singing & Vocal Solo Coach
# ==================================================================
# Built on top of vocal_trainer_lib.py + synth.py.
# """

# from __future__ import annotations

# import argparse
# import bisect
# import math
# import os
# import time
# import wave
# from typing import Any, Dict, List, Optional, Tuple

# import cv2
# import numpy as np

# import vocal_trainer_lib as vtl
# from vocal_trainer_lib import (
#     AudioSession,
#     RANGE_ORDER,
#     SR,
#     SpeakerSafeBackingRenderer,
#     VOCAL_RANGES,
#     VocalPerformanceTracker,
#     VocalRangeProfile,
#     VocalSong,
#     VocalSongCompiler,
#     YinPitchTracker,
#     classify_register,
#     compute_auto_transpose,
#     discover_song_catalog,
#     midi_to_freq,
#     midi_to_name,
#     pc_name,
# )

# W, H = 1600, 900
# WIN_NAME = "Vocal Studio Coach — Singing & Vocal Solo Trainer"

# HWY_BOX = (22, 82, 1228, 610)
# SIDE_BOX = (1244, 82, 1578, 610)
# LYRIC_BOX = (22, 624, 1578, 826)
# PROG_BAR = (22, 842, 1578, 856)

# BG_TOP = (30, 22, 18)
# BG_BOT = (16, 12, 10)
# PANEL_BG = (38, 29, 25)
# PANEL_DARK = (26, 20, 17)
# PANEL_BORDER = (78, 64, 56)

# INK_BRIGHT = (248, 245, 240)
# INK_MUTED = (175, 168, 162)
# INK_DIM = (118, 112, 108)

# COL_PERFECT = (130, 232, 95)
# COL_GREAT = (245, 208, 70)
# COL_CLOSE = (75, 195, 250)
# COL_OFF = (96, 106, 245)
# COL_GOLD = (80, 210, 255)
# COL_VIOLET = (242, 130, 195)
# COL_SOLO = (255, 168, 110)


# # ==============================================================================
# # DEFENSIVE ADAPTERS (ZERO ATTRIBUTE ERROR / ZERO THREAD MUTATION RISK)
# # ==============================================================================

# def _safe_get_last_frame(tracker: Any) -> Any:
#     if hasattr(tracker, "get_last_frame"):
#         return tracker.get_last_frame()
#     if hasattr(tracker, "last_frame"):
#         return tracker.last_frame
#     return vtl.PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)


# def _safe_get_last_eval(sess: Any) -> Dict[str, Any]:
#     if hasattr(sess, "get_last_eval"):
#         return sess.get_last_eval()
#     if hasattr(sess, "last_eval"):
#         return dict(sess.last_eval)
#     return {
#         "target_note": None, "target_midi": None, "cents_err": 0.0,
#         "tier": "unvoiced", "effective_midi": 0.0, "raw_midi": 0.0,
#         "octave_shift": 0, "improv_role": "",
#     }


# def _safe_perf_snapshot(perf: Any) -> Dict[str, Any]:
#     if hasattr(perf, "snapshot"):
#         return perf.snapshot()
#     trail = list(getattr(perf, "trail", []))
#     popups = list(getattr(perf, "popups", []))
#     summ = perf.summary() if hasattr(perf, "summary") else {}
#     return {
#         "trail": trail,
#         "popups": popups,
#         "summary": summ,
#         "total_score": getattr(perf, "total_score", 0),
#         "combo": getattr(perf, "combo", 0),
#         "last_vibrato_hz": getattr(perf, "last_vibrato_hz", 0.0),
#         "last_vibrato_cents": getattr(perf, "last_vibrato_cents", 0.0),
#     }


# def _safe_set_octave_free(perf: Any, enabled: bool) -> None:
#     if hasattr(perf, "set_octave_free"):
#         perf.set_octave_free(enabled)
#     else:
#         perf.octave_free = enabled


# # ==============================================================================
# # DRAWING, INPUT & GEOMETRY UTILITIES
# # ==============================================================================

# def clamp(val: float, lo: float, hi: float) -> float:
#     return lo if val < lo else (hi if val > hi else val)


# def lerp(a: float, b: float, t: float) -> float:
#     return a + (b - a) * t


# def hex_to_bgr(hx: str, default: Tuple[int, int, int] = (245, 195, 65)) -> Tuple[int, int, int]:
#     s = hx.strip().lstrip("#")
#     if len(s) != 6:
#         return default
#     try:
#         r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
#         return (b, g, r)
#     except ValueError:
#         return default


# def blend_bgr(
#     c1: Tuple[int, int, int],
#     c2: Tuple[int, int, int],
#     alpha: float,
# ) -> Tuple[int, int, int]:
#     a = clamp(alpha, 0.0, 1.0)
#     return (
#         int(round(c1[0] * (1.0 - a) + c2[0] * a)),
#         int(round(c1[1] * (1.0 - a) + c2[1] * a)),
#         int(round(c1[2] * (1.0 - a) + c2[2] * a)),
#     )


# def contrast_ink(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
#     lum = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
#     return (20, 18, 18) if lum > 152 else (246, 245, 242)


# def sanitize_ascii(text: str) -> str:
#     rep = {
#         "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
#         "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u266a": "*",
#         "\u266b": "*", "\u00b7": "-", "\u2022": "-",
#     }
#     for k, v in rep.items():
#         text = text.replace(k, v)
#     return text.encode("ascii", errors="ignore").decode("ascii")


# def tier_color(tier: str) -> Tuple[int, int, int]:
#     if tier == "perfect":
#         return COL_PERFECT
#     if tier == "great":
#         return COL_GREAT
#     if tier == "close":
#         return COL_CLOSE
#     if tier == "off":
#         return COL_OFF
#     return INK_DIM


# def draw_round_rect(
#     img: np.ndarray,
#     x1: int,
#     y1: int,
#     x2: int,
#     y2: int,
#     color: Tuple[int, int, int],
#     radius: int = 10,
#     thickness: int = -1,
#     alpha: float = 1.0,
# ) -> None:
#     if x2 <= x1 or y2 <= y1:
#         return
#     r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

#     def _paint(target: np.ndarray) -> None:
#         if r <= 1:
#             cv2.rectangle(target, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
#             return
#         if thickness < 0:
#             cv2.rectangle(target, (x1 + r, y1), (x2 - r, y2), color, -1)
#             cv2.rectangle(target, (x1, y1 + r), (x2, y2 - r), color, -1)
#             for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
#                 cv2.circle(target, (cx, cy), r, color, -1, cv2.LINE_AA)
#         else:
#             cv2.line(target, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
#             cv2.line(target, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
#             cv2.line(target, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
#             cv2.line(target, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
#             cv2.ellipse(target, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
#             cv2.ellipse(target, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
#             cv2.ellipse(target, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
#             cv2.ellipse(target, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)

#     if alpha >= 0.999:
#         _paint(img)
#     elif alpha > 0.01:
#         px1, py1 = max(0, x1 - 2), max(0, y1 - 2)
#         px2, py2 = min(img.shape[1], x2 + 2), min(img.shape[0], y2 + 2)
#         if px2 > px1 and py2 > py1:
#             roi = img[py1:py2, px1:px2]
#             overlay = roi.copy()
#             if r <= 1:
#                 cv2.rectangle(overlay, (x1 - px1, y1 - py1), (x2 - px1, y2 - py1), color, thickness, cv2.LINE_AA)
#             else:
#                 draw_round_rect(overlay, x1 - px1, y1 - py1, x2 - px1, y2 - py1, color, r, thickness, 1.0)
#             cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


# def put_text(
#     img: np.ndarray,
#     text: str,
#     pos: Tuple[int, int],
#     scale: float = 0.6,
#     color: Tuple[int, int, int] = INK_BRIGHT,
#     thickness: int = 1,
#     font: int = cv2.FONT_HERSHEY_DUPLEX,
#     align: str = "left",
#     shadow: bool = True,
# ) -> Tuple[int, int]:
#     txt = sanitize_ascii(str(text))
#     if not txt:
#         return 0, 0
#     (tw, th), _ = cv2.getTextSize(txt, font, scale, thickness)
#     x, y = int(pos[0]), int(pos[1])
#     if align == "center":
#         x -= tw // 2
#     elif align == "right":
#         x -= tw
#     if shadow:
#         cv2.putText(img, txt, (x + 1, y + 1), font, scale, (10, 8, 8), thickness + 1, cv2.LINE_AA)
#     cv2.putText(img, txt, (x, y), font, scale, color, thickness, cv2.LINE_AA)
#     return tw, th


# def make_studio_gradient(w: int = W, h: int = H) -> np.ndarray:
#     y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
#     top = np.array(BG_TOP, dtype=np.float32)[None, None, :]
#     bot = np.array(BG_BOT, dtype=np.float32)[None, None, :]
#     bg = (top * (1.0 - y) + bot * y).astype(np.uint8)
#     bg = np.broadcast_to(bg, (h, w, 3)).copy()
#     cx, cy = int(w * 0.40), int(h * 0.38)
#     yy, xx = np.ogrid[:h, :w]
#     dist2 = ((xx - cx) / 560.0) ** 2 + ((yy - cy) / 340.0) ** 2
#     glow = np.exp(-dist2 * 1.4)[:, :, None] * 18.0
#     bg = np.clip(bg.astype(np.float32) + glow, 0, 255).astype(np.uint8)
#     return bg


# def _save_stereo_wav(path: str, audio: np.ndarray, sr: int = SR) -> None:
#     arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
#     if arr.ndim == 1:
#         arr = np.column_stack((arr, arr))
#     pcm = (arr * 32767.0).astype(np.int16)
#     with wave.open(path, "wb") as wf:
#         wf.setnchannels(2)
#         wf.setsampwidth(2)
#         wf.setframerate(int(sr))
#         wf.writeframes(pcm.tobytes())


# def _poll_key(delay_ms: int = 16) -> Optional[str]:
#     raw = cv2.waitKeyEx(delay_ms)
#     if raw < 0:
#         return None
#     low16 = raw & 0xFFFF
#     if raw in (63232, 65362, 2490368) or low16 in (63232, 65362):
#         return "UP"
#     if raw in (63233, 65364, 2621440) or low16 in (63233, 65364):
#         return "DOWN"
#     if raw in (63234, 65361, 2424832) or low16 in (63234, 65361):
#         return "LEFT"
#     if raw in (63235, 65363, 2555904) or low16 in (63235, 65363):
#         return "RIGHT"
#     if raw in (10, 13, 141):
#         return "ENTER"
#     k = raw & 0xFF
#     if k == 255:
#         return None
#     if k == 27:
#         return "ESC"
#     if k in (10, 13):
#         return "ENTER"
#     if k == 32:
#         return "SPACE"
#     if 32 < k < 127:
#         return chr(k)
#     return None


# # ==============================================================================
# # SINGING ARENA RENDERER
# # ==============================================================================

# class SingingArenaRenderer:
#     def __init__(
#         self,
#         song: VocalSong,
#         profile: VocalRangeProfile,
#         speaker_safe: bool = True,
#         octave_free: bool = True,
#     ) -> None:
#         self.song = song
#         self.profile = profile
#         self.speaker_safe = speaker_safe
#         self.octave_free = octave_free
#         self.bg_template = make_studio_gradient(W, H)

#         self.window_past_s = 1.6
#         self.window_future_s = 4.6
#         self.midi_span = 19.0
#         self._center_midi = self._initial_center()
#         self._rta_smooth = np.zeros(16, dtype=np.float32)
#         self._status_toast: Tuple[str, float] = ("", 0.0)

#     def set_song(
#         self,
#         song: VocalSong,
#         profile: VocalRangeProfile,
#         speaker_safe: bool,
#         octave_free: bool,
#         preserve_view: bool = False,
#     ) -> None:
#         self.song = song
#         self.profile = profile
#         self.speaker_safe = speaker_safe
#         self.octave_free = octave_free
#         if not preserve_view:
#             self._center_midi = self._initial_center()

#     def push_toast(self, msg: str, duration_s: float = 2.4) -> None:
#         self._status_toast = (msg, time.time() + duration_s)

#     def _initial_center(self) -> float:
#         if self.song.notes:
#             return 0.5 * (self.song.vocal_min_midi + self.song.vocal_max_midi)
#         return 0.5 * (self.profile.min_midi + self.profile.max_midi)

#     def _compute_target_center(self, t: float) -> float:
#         t0 = t - 0.8
#         t1 = t + 4.0
#         idx0 = max(0, bisect.bisect_left(self.song.note_t0s, t0) - 1)
#         vals: List[float] = []
#         for idx in range(idx0, len(self.song.notes)):
#             vn = self.song.notes[idx]
#             if vn.t0 > t1:
#                 break
#             if vn.t1 >= t0:
#                 vals.append(vn.midi)
#         if vals:
#             tgt = float(np.median(vals))
#             self._center_midi = lerp(self._center_midi, tgt, 0.10)
#         return self._center_midi

#     def _midi_to_y(self, midi: float, center_m: float, y1: int, y2: int) -> int:
#         pad = 36
#         usable = max(40, (y2 - y1) - 2 * pad)
#         norm = (midi - (center_m - self.midi_span * 0.5)) / self.midi_span
#         return int(round((y2 - pad) - norm * usable))

#     def _time_to_x(self, t_evt: float, t_now: float, x1: int, x2: int) -> int:
#         left_pad = 68
#         usable = max(100, (x2 - x1) - left_pad)
#         tot_w = self.window_past_s + self.window_future_s
#         u = (t_evt - (t_now - self.window_past_s)) / tot_w
#         return int(round(x1 + left_pad + u * usable))

#     def render_frame(
#         self,
#         t: float,
#         perf: VocalPerformanceTracker,
#         last_eval: Dict[str, Any],
#         spec_row: Optional[np.ndarray],
#         mic_rms: float = 0.0,
#         bleed_blocked: bool = False,
#         vib_hz: float = 0.0,
#         vib_cents: float = 0.0,
#         paused: bool = False,
#         loop_bar_idx: Optional[int] = None,
#         backend_name: str = "",
#     ) -> np.ndarray:
#         frame = self.bg_template.copy()
#         song = self.song

#         snap = _safe_perf_snapshot(perf)
#         trail_pts = snap["trail"]
#         popups = snap["popups"]
#         summ = snap["summary"]
#         total_score = snap["total_score"]
#         combo = snap["combo"]

#         bar = perf.active_bar_at(t)
#         slot = perf.active_slot_at(t)
#         sec = song.sections[bar.sec_idx] if bar is not None else song.sections[0]
#         sec_col = hex_to_bgr(sec.color_hex, COL_GREAT)

#         # 1. HEADER BAR
#         draw_round_rect(frame, 22, 12, W - 22, 70, PANEL_BG, radius=10, alpha=0.92)
#         draw_round_rect(frame, 22, 12, W - 22, 70, PANEL_BORDER, radius=10, thickness=1)

#         draw_round_rect(frame, 32, 20, 266, 62, sec_col, radius=8, alpha=0.94)
#         put_text(frame, sec.name.upper()[:18], (149, 44), scale=0.58, color=contrast_ink(sec_col), thickness=2, align="center", shadow=False)
#         put_text(frame, sec.subtitle[:26], (149, 58), scale=0.38, color=contrast_ink(sec_col), thickness=1, align="center", shadow=False)

#         put_text(frame, song.title[:34], (286, 40), scale=0.68, color=INK_BRIGHT, thickness=2)
#         meta_str = f"Key: {song.key_label or 'C'}  |  {song.bpm:.0f} BPM ({song.tempo_scale:.2f}x)  |  Range: {self.profile.label}"
#         put_text(frame, meta_str, (286, 61), scale=0.44, color=INK_MUTED, thickness=1)

#         draw_round_rect(frame, 1140, 18, W - 32, 64, PANEL_DARK, radius=8, alpha=0.95)
#         put_text(frame, f"SCORE {total_score:,}", (1158, 40), scale=0.54, color=COL_GOLD, thickness=2)
#         put_text(frame, f"COMBO {combo}x", (1158, 58), scale=0.42, color=COL_GREAT if combo >= 5 else INK_MUTED, thickness=1)
#         acc_str = f"{summ['accuracy_pct']:.0f}% ({summ['grade']})"
#         put_text(frame, acc_str, (W - 46, 48), scale=0.60, color=COL_PERFECT if summ["accuracy_pct"] >= 80 else INK_BRIGHT, thickness=2, align="right")

#         # 2. PITCH HIGHWAY
#         hx1, hy1, hx2, hy2 = HWY_BOX
#         draw_round_rect(frame, hx1, hy1, hx2, hy2, PANEL_DARK, radius=12, alpha=0.94)
#         draw_round_rect(frame, hx1, hy1, hx2, hy2, PANEL_BORDER, radius=12, thickness=1)

#         center_m = self._compute_target_center(t)
#         m_lo = int(math.floor(center_m - self.midi_span * 0.5)) - 1
#         m_hi = int(math.ceil(center_m + self.midi_span * 0.5)) + 1

#         for m in range(m_lo, m_hi + 1):
#             yy = self._midi_to_y(float(m), center_m, hy1, hy2)
#             if yy < hy1 + 18 or yy > hy2 - 14:
#                 continue
#             pc = m % 12
#             is_c = (pc == 0)
#             is_white = pc in (0, 2, 4, 5, 7, 9, 11)
#             line_col = (72, 60, 52) if is_c else ((48, 39, 34) if is_white else (34, 28, 25))
#             cv2.line(frame, (hx1 + 62, yy), (hx2 - 10, yy), line_col, 1, cv2.LINE_AA)
#             if is_c or pc in (4, 7, 9):
#                 put_text(frame, midi_to_name(m, song.prefer_flats), (hx1 + 56, yy + 4), scale=0.42, color=INK_BRIGHT if is_c else INK_DIM, align="right", shadow=False)

#         t_left = t - self.window_past_s
#         t_right = t + self.window_future_s
#         now_x = self._time_to_x(t, t, hx1, hx2)

#         b_start = max(0, bisect.bisect_left(song.bar_t0s, t_left) - 1)
#         for b_idx in range(b_start, len(song.bars)):
#             b = song.bars[b_idx]
#             if b.t0 > t_right:
#                 break
#             if b.t1 < t_left:
#                 continue

#             bx0 = max(hx1 + 64, self._time_to_x(b.t0, t, hx1, hx2))
#             bx1 = min(hx2 - 8, self._time_to_x(b.t1, t, hx1, hx2))

#             if b.solo_mode == "improv_zone" and bx1 > bx0 + 4:
#                 draw_round_rect(frame, bx0, hy1 + 10, bx1, hy2 - 10, (55, 40, 68), radius=6, alpha=0.35)
#                 b_sec = song.sections[b.sec_idx]
#                 for cslot in b.chords:
#                     cx0 = max(hx1 + 64, self._time_to_x(cslot.t0, t, hx1, hx2))
#                     cx1 = min(hx2 - 8, self._time_to_x(cslot.t1, t, hx1, hx2))
#                     if cx1 <= cx0 + 4:
#                         continue
#                     cdef = song.chords[cslot.chord_name]
#                     roi = frame[hy1 + 10 : hy2 - 10, cx0:cx1]
#                     overlay = roi.copy()
#                     for m in range(m_lo, m_hi + 1):
#                         pc = m % 12
#                         yy = self._midi_to_y(float(m), center_m, hy1, hy2)
#                         if yy < hy1 + 22 or yy > hy2 - 18:
#                             continue
#                         ry = yy - (hy1 + 10)
#                         if pc == cdef.root_pc:
#                             cv2.rectangle(overlay, (0, ry - 6), (cx1 - cx0, ry + 6), (48, 145, 195), -1)
#                         elif pc in cdef.triad_pcs:
#                             cv2.rectangle(overlay, (0, ry - 5), (cx1 - cx0, ry + 5), (145, 120, 48), -1)
#                         elif pc in cdef.color_pcs:
#                             cv2.rectangle(overlay, (0, ry - 4), (cx1 - cx0, ry + 4), (135, 72, 118), -1)
#                         elif pc in b_sec.scale_pcs:
#                             cv2.rectangle(overlay, (0, ry - 2), (cx1 - cx0, ry + 2), (72, 76, 62), -1)
#                     cv2.addWeighted(overlay, 0.55, roi, 0.45, 0.0, dst=roi)
#                     put_text(frame, cslot.chord_name, (cx0 + 8, hy1 + 32), scale=0.46, color=COL_GOLD, thickness=1)

#             if bx0 > hx1 + 64:
#                 is_loop = (loop_bar_idx == b.bar_idx)
#                 b_col = COL_GOLD if is_loop else (90, 76, 68)
#                 cv2.line(frame, (bx0, hy1 + 8), (bx0, hy2 - 8), b_col, 2 if is_loop else 1)
#                 put_text(frame, f"{b.bar_num}", (bx0 + 5, hy1 + 20), scale=0.38, color=COL_GOLD if is_loop else INK_DIM, shadow=False)

#             for bt in range(1, song.beats_per_bar):
#                 bt_t = b.t0 + bt * song.spb
#                 if t_left <= bt_t <= t_right:
#                     btx = self._time_to_x(bt_t, t, hx1, hx2)
#                     if hx1 + 64 < btx < hx2 - 8:
#                         cv2.line(frame, (btx, hy1 + 14), (btx, hy2 - 14), (44, 35, 31), 1)

#         # Target Vocal Note Pills
#         n_start = max(0, bisect.bisect_left(song.note_t0s, t_left) - 1)
#         for idx in range(n_start, len(song.notes)):
#             vn = song.notes[idx]
#             if vn.t0 > t_right:
#                 break
#             if vn.t1 < t_left:
#                 continue

#             nx0 = max(hx1 + 64, self._time_to_x(vn.t0, t, hx1, hx2))
#             nx1 = min(hx2 - 8, self._time_to_x(vn.t1, t, hx1, hx2))
#             if nx1 <= nx0 + 2:
#                 continue

#             ny = self._midi_to_y(vn.midi, center_m, hy1, hy2)
#             ny_end = self._midi_to_y(vn.slide_to_midi if vn.slide_to_midi is not None else vn.midi, center_m, hy1, hy2)
#             is_cur = (vn.t0 - 0.03) <= t <= (vn.t1 + 0.04)
#             is_past = vn.t1 < t

#             vn_sec_col = hex_to_bgr(song.sections[vn.sec_idx].color_hex, sec_col)
#             base_col = COL_SOLO if vn.is_solo_riff else vn_sec_col
#             if is_cur:
#                 pill_col = blend_bgr(base_col, (255, 255, 255), 0.25)
#             elif is_past:
#                 pill_col = blend_bgr(base_col, PANEL_DARK, 0.58)
#             else:
#                 pill_col = blend_bgr(base_col, PANEL_DARK, 0.20)

#             if vn.slide_to_midi is not None:
#                 pts = np.array([
#                     [nx0, ny - 10], [nx1, ny_end - 10],
#                     [nx1, ny_end + 10], [nx0, ny + 10],
#                 ], dtype=np.int32)
#                 cv2.fillPoly(frame, [pts], pill_col, cv2.LINE_AA)
#                 cv2.polylines(frame, [pts], True, INK_BRIGHT if is_cur else base_col, 2 if is_cur else 1, cv2.LINE_AA)
#             else:
#                 draw_round_rect(frame, nx0, ny - 12, nx1, ny + 12, pill_col, radius=8)
#                 if is_cur:
#                     draw_round_rect(frame, nx0 - 1, ny - 13, nx1 + 1, ny + 13, INK_BRIGHT, radius=9, thickness=2)

#             if vn.art == "vibrato" and (nx1 - nx0) > 28:
#                 wv_pts = []
#                 for wx in range(nx0 + 6, nx1 - 4, 4):
#                     wy = ny + int(round(3.5 * math.sin((wx - nx0) * 0.25)))
#                     wv_pts.append([wx, wy])
#                 if len(wv_pts) >= 2:
#                     cv2.polylines(frame, [np.array(wv_pts, dtype=np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)

#             pill_w = nx1 - nx0
#             ink_p = contrast_ink(pill_col)
#             if pill_w >= 40 and vn.syllable:
#                 lbl = vn.syllable[: max(3, pill_w // 10)]
#                 put_text(frame, lbl, (nx0 + 8, ny + 5), scale=0.45, color=ink_p, thickness=1, shadow=False)
#             if pill_w >= 26 and nx0 + 34 < hx2:
#                 put_text(frame, vn.label, (nx0 + 4, max(hy1 + 26, ny - 16)), scale=0.38, color=INK_BRIGHT if is_cur else INK_MUTED, shadow=True)

#         # Playhead Line
#         cv2.line(frame, (now_x, hy1 + 6), (now_x, hy2 - 6), (255, 248, 225), 2, cv2.LINE_AA)
#         cv2.circle(frame, (now_x, hy1 + 10), 4, COL_GOLD, -1, cv2.LINE_AA)

#         # Live Sung Pitch Trail
#         prev_pt: Optional[Tuple[int, int]] = None
#         prev_tp_t: float = -1e9
#         for tp in trail_pts:
#             if tp.t < t_left or tp.t > t + 0.05 or tp.tier == "unvoiced" or tp.sung_midi <= 1.0:
#                 prev_pt = None
#                 continue
#             if tp.t < prev_tp_t or (tp.t - prev_tp_t) > 0.14:
#                 prev_pt = None
#             tx = self._time_to_x(tp.t, t, hx1, hx2)
#             ty = int(clamp(self._midi_to_y(tp.sung_midi, center_m, hy1, hy2), hy1 + 14, hy2 - 14))
#             col = tier_color(tp.tier)
#             if prev_pt is not None and abs(tx - prev_pt[0]) < 45 and abs(ty - prev_pt[1]) < 95:
#                 cv2.line(frame, prev_pt, (tx, ty), col, 4, cv2.LINE_AA)
#             prev_pt = (tx, ty)
#             prev_tp_t = tp.t

#         # Live Singer Cursor Orb
#         eff_m = float(last_eval.get("effective_midi", 0.0))
#         raw_m = float(last_eval.get("raw_midi", 0.0))
#         tier = str(last_eval.get("tier", "unvoiced"))
#         oct_sh = int(last_eval.get("octave_shift", 0))
#         if tier != "unvoiced" and eff_m > 1.0:
#             cy = int(clamp(self._midi_to_y(eff_m, center_m, hy1, hy2), hy1 + 16, hy2 - 16))
#             orb_col = tier_color(tier)
#             cv2.circle(frame, (now_x, cy), 13, orb_col, 2, cv2.LINE_AA)
#             cv2.circle(frame, (now_x, cy), 7, (255, 255, 255), -1, cv2.LINE_AA)
#             badge = f"{midi_to_name(raw_m or eff_m, song.prefer_flats)}" + (" (OCT)" if oct_sh != 0 else "")
#             put_text(frame, badge, (now_x + 16, cy + 4), scale=0.45, color=orb_col, thickness=2)

#         # Floating Popups
#         for pop in popups:
#             age = t - pop.t_created
#             if 0.0 <= age <= 1.1:
#                 py = int(clamp(self._midi_to_y(pop.midi, center_m, hy1, hy2) - int(age * 36), hy1 + 26, hy2 - 18))
#                 put_text(frame, pop.text, (now_x + 28, py), scale=0.58, color=tier_color(pop.tier), thickness=2)

#         # Top-Right Mode & Register Badges
#         reg_lbl = classify_register(raw_m or eff_m, self.profile) if tier != "unvoiced" else ""
#         mode_tags = [
#             "OCTAVE-FREE" if self.octave_free else "EXACT OCT",
#             "SPEAKER-SAFE" if self.speaker_safe else "HEADPHONES",
#         ]
#         if reg_lbl:
#             mode_tags.append(reg_lbl)
#         tag_x = hx2 - 14
#         for tag in reversed(mode_tags):
#             (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
#             bx = tag_x - tw - 18
#             tcol = COL_GOLD if tag in ("CHEST", "MIX", "HEAD") else ((72, 118, 76) if tag == "SPEAKER-SAFE" else (115, 78, 52))
#             draw_round_rect(frame, bx, hy1 + 10, tag_x, hy1 + 32, tcol, radius=6, alpha=0.88)
#             put_text(frame, tag, (bx + 9, hy1 + 25), scale=0.40, color=INK_BRIGHT, thickness=1, shadow=False)
#             tag_x = bx - 8

#         # Count-in Overlay
#         if t < song.ci_end_s:
#             rem_b = int(math.ceil((song.ci_end_s - t) / max(0.05, song.spb)))
#             draw_round_rect(frame, (hx1 + hx2) // 2 - 120, (hy1 + hy2) // 2 - 58, (hx1 + hx2) // 2 + 120, (hy1 + hy2) // 2 + 58, PANEL_BG, radius=14, alpha=0.92)
#             draw_round_rect(frame, (hx1 + hx2) // 2 - 120, (hy1 + hy2) // 2 - 58, (hx1 + hx2) // 2 + 120, (hy1 + hy2) // 2 + 58, COL_GOLD, radius=14, thickness=2)
#             put_text(frame, f"COUNT-IN: {max(1, rem_b)}", ((hx1 + hx2) // 2, (hy1 + hy2) // 2 + 6), scale=0.95, color=COL_GOLD, thickness=2, align="center")
#             put_text(frame, "Take a calm breath...", ((hx1 + hx2) // 2, (hy1 + hy2) // 2 + 38), scale=0.48, color=INK_MUTED, align="center")

#         if paused:
#             draw_round_rect(frame, (hx1 + hx2) // 2 - 90, hy1 + 48, (hx1 + hx2) // 2 + 90, hy1 + 88, (40, 40, 180), radius=8, alpha=0.92)
#             put_text(frame, "PAUSED", ((hx1 + hx2) // 2, hy1 + 75), scale=0.68, color=INK_BRIGHT, thickness=2, align="center")

#         # 3. SIDE PRECISION TUNER & MONITOR
#         sx1, sy1, sx2, sy2 = SIDE_BOX
#         scx = (sx1 + sx2) // 2
#         draw_round_rect(frame, sx1, sy1, sx2, sy2, PANEL_BG, radius=12, alpha=0.94)
#         draw_round_rect(frame, sx1, sy1, sx2, sy2, PANEL_BORDER, radius=12, thickness=1)

#         put_text(frame, "PRECISION PITCH TUNER", (scx, sy1 + 26), scale=0.48, color=INK_MUTED, thickness=1, align="center")

#         tgt_m = last_eval.get("target_midi")
#         cents_err = float(last_eval.get("cents_err", 0.0))
#         if tier != "unvoiced" and (raw_m > 1.0 or eff_m > 1.0):
#             disp_m = raw_m if raw_m > 1.0 else eff_m
#             note_txt = midi_to_name(disp_m, song.prefer_flats)
#             hz_txt = f"{midi_to_freq(disp_m):.1f} Hz"
#             n_col = tier_color(tier)
#         else:
#             note_txt = "--"
#             hz_txt = "Sing into mic"
#             n_col = INK_DIM

#         put_text(frame, note_txt, (scx, sy1 + 82), scale=1.55, color=n_col, thickness=3, align="center")
#         put_text(frame, hz_txt, (scx, sy1 + 106), scale=0.44, color=INK_MUTED, align="center")

#         if tgt_m is not None:
#             oct_tag = f" ({-oct_sh:+d} oct)" if (tier != "unvoiced" and oct_sh != 0) else ""
#             tgt_txt = f"Target: {midi_to_name(tgt_m, song.prefer_flats)}{oct_tag}"
#         else:
#             tgt_txt = "Target: Freestyle / Rest"
#         put_text(frame, tgt_txt, (scx, sy1 + 128), scale=0.44, color=COL_GOLD if tgt_m is not None else INK_DIM, align="center")

#         arc_cx, arc_cy, arc_r = scx, sy1 + 236, 86
#         cv2.ellipse(frame, (arc_cx, arc_cy), (arc_r, arc_r), 0, 200, 340, (68, 56, 50), 8, cv2.LINE_AA)
#         cv2.ellipse(frame, (arc_cx, arc_cy), (arc_r, arc_r), 0, 255, 285, COL_PERFECT, 8, cv2.LINE_AA)
#         put_text(frame, "-50c", (arc_cx - arc_r - 6, arc_cy - 10), scale=0.38, color=INK_DIM, align="right", shadow=False)
#         put_text(frame, "0c", (arc_cx, arc_cy - arc_r - 10), scale=0.38, color=COL_PERFECT, align="center", shadow=False)
#         put_text(frame, "+50c", (arc_cx + arc_r + 6, arc_cy - 10), scale=0.38, color=INK_DIM, align="left", shadow=False)

#         if tier != "unvoiced":
#             c_clamped = clamp(cents_err, -50.0, 50.0)
#             ang = math.radians(270.0 + (c_clamped / 50.0) * 70.0)
#             nx = int(round(arc_cx + (arc_r - 12) * math.cos(ang)))
#             ny_a = int(round(arc_cy + (arc_r - 12) * math.sin(ang)))
#             cv2.line(frame, (arc_cx, arc_cy), (nx, ny_a), n_col, 3, cv2.LINE_AA)
#             cv2.circle(frame, (arc_cx, arc_cy), 6, n_col, -1, cv2.LINE_AA)
#             c_dir = "ON PITCH" if abs(cents_err) <= 15 else ("SHARP" if cents_err > 0 else "FLAT")
#             put_text(frame, f"{cents_err:+.0f}c  ({c_dir})", (scx, arc_cy + 24), scale=0.46, color=n_col, thickness=1, align="center")
#         else:
#             cv2.line(frame, (arc_cx, arc_cy), (arc_cx, arc_cy - arc_r + 14), INK_DIM, 2, cv2.LINE_AA)
#             cv2.circle(frame, (arc_cx, arc_cy), 5, INK_DIM, -1, cv2.LINE_AA)
#             put_text(frame, "Waiting for voice...", (scx, arc_cy + 24), scale=0.43, color=INK_DIM, align="center")

#         my_bar = sy1 + 292
#         put_text(frame, "MIC INPUT & BLEED GUARD", (sx1 + 18, my_bar), scale=0.40, color=INK_MUTED)
#         draw_round_rect(frame, sx1 + 18, my_bar + 10, sx2 - 18, my_bar + 28, PANEL_DARK, radius=5)
#         rms_fill = clamp(mic_rms / 0.14, 0.0, 1.0)
#         fw = int(round((sx2 - sx1 - 36) * rms_fill))
#         m_col = COL_CLOSE if bleed_blocked else (COL_PERFECT if tier != "unvoiced" else (85, 80, 75))
#         if fw > 4:
#             draw_round_rect(frame, sx1 + 18, my_bar + 10, sx1 + 18 + fw, my_bar + 28, m_col, radius=5)
#         b_status = "BLEED GUARDED (SPEAKER)" if bleed_blocked else ("VOICE LOCKED" if tier != "unvoiced" else "SILENT / LISTENING")
#         put_text(frame, b_status, (sx1 + 18, my_bar + 46), scale=0.40, color=COL_CLOSE if bleed_blocked else (COL_PERFECT if tier != "unvoiced" else INK_DIM))

#         vy_box = sy1 + 356
#         draw_round_rect(frame, sx1 + 16, vy_box, sx2 - 16, vy_box + 54, PANEL_DARK, radius=8)
#         put_text(frame, "VIBRATO METER", (sx1 + 28, vy_box + 20), scale=0.40, color=INK_MUTED)
#         if vib_hz > 0.0:
#             put_text(frame, f"{vib_hz:.1f} Hz  |  +/-{vib_cents:.0f}c", (sx1 + 28, vy_box + 42), scale=0.46, color=COL_VIOLET, thickness=1)
#         else:
#             put_text(frame, "Hold long note with gentle pulse", (sx1 + 28, vy_box + 42), scale=0.38, color=INK_DIM)

#         ry_box = sy1 + 424
#         put_text(frame, "BACKING SPECTRUM", (sx1 + 18, ry_box + 12), scale=0.38, color=INK_DIM)
#         if spec_row is not None and len(spec_row) == 16:
#             self._rta_smooth = 0.65 * self._rta_smooth + 0.35 * spec_row
#         else:
#             self._rta_smooth *= 0.85
#         bar_w = (sx2 - sx1 - 36) / 16.0
#         for b_i in range(16):
#             bx0 = int(round(sx1 + 18 + b_i * bar_w + 2))
#             bx1 = int(round(sx1 + 18 + (b_i + 1) * bar_w - 2))
#             bh = int(round(clamp(float(self._rta_smooth[b_i]), 0.05, 1.0) * 66))
#             cv2.rectangle(frame, (bx0, sy2 - 16 - bh), (bx1, sy2 - 16), blend_bgr(sec_col, COL_GOLD, b_i / 15.0), -1)

#         # 4. LYRICS & COACHING STAGE
#         lx1, ly1, lx2, ly2 = LYRIC_BOX
#         draw_round_rect(frame, lx1, ly1, lx2, ly2, PANEL_BG, radius=12, alpha=0.95)
#         draw_round_rect(frame, lx1, ly1, lx2, ly2, PANEL_BORDER, radius=12, thickness=1)

#         cname = slot.chord_name if slot is not None else "-"
#         draw_round_rect(frame, lx1 + 16, ly1 + 16, lx1 + 224, ly1 + 106, PANEL_DARK, radius=10)
#         put_text(frame, "CHORD", (lx1 + 120, ly1 + 36), scale=0.40, color=INK_DIM, align="center")
#         put_text(frame, cname, (lx1 + 120, ly1 + 78), scale=1.05, color=COL_GOLD, thickness=2, align="center")
#         if bar is not None:
#             beat_in_bar = int(clamp((t - bar.t0) / max(0.05, song.spb), 0, song.beats_per_bar - 1)) + 1
#             put_text(frame, f"Bar {bar.bar_num}/{len(song.bars)}  Beat {beat_in_bar}/{song.beats_per_bar}", (lx1 + 120, ly1 + 98), scale=0.38, color=INK_MUTED, align="center")

#         cur_x_start = lx1 + 250
#         if bar is not None and bar.solo_mode == "improv_zone":
#             improv_role = str(last_eval.get("improv_role", ""))
#             put_text(frame, "VOCAL SOLO - FREESTYLE IMPROVISATION ZONE", (cur_x_start, ly1 + 44), scale=0.68, color=COL_VIOLET, thickness=2)
#             scale_notes = " - ".join(pc_name(pc, sec.prefer_flats) for pc in sec.scale_pcs)
#             put_text(frame, f"Scale ({sec.scale_name}): {scale_notes}    |    Gold=Root   Cyan=3rd/5th   Violet=Color", (cur_x_start, ly1 + 78), scale=0.48, color=INK_BRIGHT)
#             if improv_role:
#                 put_text(frame, f"You hit: {improv_role}", (cur_x_start, ly1 + 110), scale=0.52, color=tier_color(tier), thickness=2)
#         elif bar is not None:
#             syl_notes = [n for n in bar.notes if n.syllable.strip()]
#             if syl_notes:
#                 if bar.lyric_line:
#                     put_text(frame, bar.lyric_line, (cur_x_start, ly1 + 34), scale=0.46, color=INK_MUTED)
#                 avail_w = max(200, (lx2 - 36) - cur_x_start)
#                 est_w = 0
#                 for n in syl_notes:
#                     txt_m = n.syllable + (" " if n.word_end else "-")
#                     (tw_m, _), _ = cv2.getTextSize(sanitize_ascii(txt_m), cv2.FONT_HERSHEY_DUPLEX, 0.84, 2)
#                     est_w += tw_m + (2 if n.word_end else 0)
#                 fit_scale = clamp(avail_w / max(1, est_w), 0.54, 1.0)
#                 sx_cur = cur_x_start
#                 sy_base = ly1 + 82
#                 for n in syl_notes:
#                     txt = n.syllable + (" " if n.word_end else "-")
#                     is_active = (n.t0 - 0.04) <= t <= (n.t1 + 0.05)
#                     is_done = t > n.t1 + 0.05
#                     sc_txt = (0.92 if is_active else 0.78) * fit_scale
#                     col_txt = COL_GOLD if is_active else (INK_DIM if is_done else INK_BRIGHT)
#                     tw, _ = put_text(frame, txt, (sx_cur, sy_base), scale=sc_txt, color=col_txt, thickness=2 if is_active else 1)
#                     if is_active:
#                         cv2.line(frame, (sx_cur, sy_base + 8), (sx_cur + max(8, tw - 4), sy_base + 8), COL_GOLD, 3, cv2.LINE_AA)
#                     sx_cur += tw + (2 if n.word_end else 0)
#                     if sx_cur > lx2 - 24:
#                         break
#             else:
#                 line_disp = bar.lyric_line or ("Count-In..." if t < song.ci_end_s else "Listen to the groove...")
#                 put_text(frame, line_disp, (cur_x_start, ly1 + 76), scale=0.82, color=INK_BRIGHT, thickness=2)

#             if bar.lyric_next:
#                 put_text(frame, f"NEXT: {bar.lyric_next}", (cur_x_start, ly1 + 124), scale=0.50, color=INK_MUTED)
#         else:
#             put_text(frame, f"Get ready for: {song.bars[0].lyric_line if song.bars else song.title}", (cur_x_start, ly1 + 76), scale=0.76, color=COL_GOLD, thickness=2)

#         draw_round_rect(frame, lx1 + 16, ly2 - 42, lx2 - 16, ly2 - 10, PANEL_DARK, radius=6)
#         tip_txt = sec.tip or "Support from your diaphragm, keep your jaw relaxed, and listen to the chord chimes."
#         put_text(frame, f"VOCAL COACH: {tip_txt}", (lx1 + 28, ly2 - 20), scale=0.44, color=COL_GREAT)

#         toast_msg, toast_until = self._status_toast
#         if toast_msg and time.time() < toast_until:
#             draw_round_rect(frame, W // 2 - 240, ly1 - 44, W // 2 + 240, ly1 - 8, (48, 38, 32), radius=8, alpha=0.94)
#             draw_round_rect(frame, W // 2 - 240, ly1 - 44, W // 2 + 240, ly1 - 8, COL_GOLD, radius=8, thickness=1)
#             put_text(frame, toast_msg, (W // 2, ly1 - 20), scale=0.48, color=COL_GOLD, thickness=1, align="center")

#         # 5. PROGRESS TIMELINE & HOTKEYS
#         px1, py1, px2, py2 = PROG_BAR
#         draw_round_rect(frame, px1, py1, px2, py2, PANEL_DARK, radius=6)
#         prog_u = clamp(t / max(0.1, song.total_dur_s), 0.0, 1.0)
#         fill_x = int(round(px1 + (px2 - px1) * prog_u))
#         if fill_x > px1 + 6:
#             draw_round_rect(frame, px1, py1, fill_x, py2, sec_col, radius=6)
#         for s_item in song.sections:
#             mx = int(round(px1 + (px2 - px1) * clamp(s_item.t0 / max(0.1, song.total_dur_s), 0.0, 1.0)))
#             cv2.line(frame, (mx, py1 - 2), (mx, py2 + 2), INK_BRIGHT, 1)
#         if loop_bar_idx is not None and 0 <= loop_bar_idx < len(song.bars):
#             lb = song.bars[loop_bar_idx]
#             lx_0 = int(round(px1 + (px2 - px1) * clamp(lb.t0 / max(0.1, song.total_dur_s), 0.0, 1.0)))
#             lx_1 = int(round(px1 + (px2 - px1) * clamp(lb.t1 / max(0.1, song.total_dur_s), 0.0, 1.0)))
#             cv2.rectangle(frame, (lx_0, py1 - 3), (max(lx_0 + 4, lx_1), py2 + 3), COL_GOLD, 2)

#         put_text(frame, f"{t:05.1f}s / {song.total_dur_s:05.1f}s", (px1, py2 + 24), scale=0.44, color=INK_MUTED)
#         hotkeys = "SPACE:Pause  R:Hear Phrase  L:Loop Bar  H:Headphones  O:Octave-Free  +/-:Key  F:Fit Voice  V:Range  T:Tempo  C:Calibrate  ESC:Lobby"
#         put_text(frame, hotkeys, (px2, py2 + 24), scale=0.41, color=INK_DIM, align="right")
#         if backend_name:
#             put_text(frame, f"Audio: {backend_name}", (px1 + 145, py2 + 24), scale=0.40, color=INK_DIM)

#         return frame


# # ==============================================================================
# # LOBBY, CALIBRATION & SCORECARD RENDERERS
# # ==============================================================================

# def render_lobby_frame(
#     catalog: List[Dict[str, Any]],
#     selected_idx: int,
#     range_key: str,
#     speaker_safe: bool,
#     octave_free: bool,
#     tempo_scale: float,
#     auto_fit: bool,
#     demo_mode: bool,
# ) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
#     img = make_studio_gradient(W, H)
#     hitboxes: Dict[str, Tuple[int, int, int, int]] = {}
#     profile = VOCAL_RANGES[range_key]

#     put_text(img, "VOCAL STUDIO COACH", (48, 58), scale=1.15, color=INK_BRIGHT, thickness=2)
#     put_text(img, "Real-Time Singing, Pitch Highway & Vocal Solo Trainer (Powered by synth.py)", (48, 86), scale=0.50, color=INK_MUTED)

#     lx1, ly1, lx2, ly2 = 46, 114, 960, 816
#     draw_round_rect(img, lx1, ly1, lx2, ly2, PANEL_BG, radius=14, alpha=0.95)
#     draw_round_rect(img, lx1, ly1, lx2, ly2, PANEL_BORDER, radius=14, thickness=1)
#     put_text(img, "SELECT A SONG OR VOCAL WARMUP", (lx1 + 24, ly1 + 36), scale=0.58, color=COL_GOLD, thickness=2)

#     visible_n = 7
#     win_start = max(0, min(max(0, len(catalog) - visible_n), selected_idx - 3))
#     y_cur = ly1 + 56
#     for idx in range(win_start, min(len(catalog), win_start + visible_n)):
#         item = catalog[idx]
#         cy1, cy2 = y_cur, y_cur + 88
#         is_sel = (idx == selected_idx)
#         card_col = (64, 52, 46) if is_sel else PANEL_DARK
#         draw_round_rect(img, lx1 + 20, cy1, lx2 - 20, cy2, card_col, radius=10)
#         if is_sel:
#             draw_round_rect(img, lx1 + 20, cy1, lx2 - 20, cy2, COL_GOLD, radius=10, thickness=2)
#         hitboxes[f"song_{idx}"] = (lx1 + 20, cy1, lx2 - 20, cy2)

#         put_text(img, item["title"][:44], (lx1 + 38, cy1 + 34), scale=0.66, color=COL_GOLD if is_sel else INK_BRIGHT, thickness=2)
#         sub = f"{item['genre']}  |  {item['bpm']:.0f} BPM  |  Key: {item['key'] or 'C'}  |  Range: {item['range_str']}  |  {item['duration_s']:.0f}s"
#         put_text(img, sub, (lx1 + 38, cy1 + 64), scale=0.44, color=INK_MUTED)
#         if item["has_vocal_solo"]:
#             draw_round_rect(img, lx2 - 178, cy1 + 24, lx2 - 36, cy1 + 54, (130, 82, 52), radius=6)
#             put_text(img, "VOCAL SOLO", (lx2 - 107, cy1 + 44), scale=0.42, color=INK_BRIGHT, align="center", shadow=False)
#         y_cur += 98

#     rx1, ry1, rx2, ry2 = 986, 114, W - 46, 816
#     draw_round_rect(img, rx1, ry1, rx2, ry2, PANEL_BG, radius=14, alpha=0.95)
#     draw_round_rect(img, rx1, ry1, rx2, ry2, PANEL_BORDER, radius=14, thickness=1)
#     put_text(img, "VOCAL RIG & SETTINGS", (rx1 + 24, ry1 + 36), scale=0.58, color=COL_GOLD, thickness=2)

#     sel_item = catalog[selected_idx] if catalog else None
#     if sel_item:
#         put_text(img, sel_item["title"][:34], (rx1 + 24, ry1 + 74), scale=0.62, color=INK_BRIGHT, thickness=2)
#         desc = sel_item.get("description", "")[:110]
#         put_text(img, desc[:55], (rx1 + 24, ry1 + 102), scale=0.42, color=INK_MUTED)
#         if len(desc) > 55:
#             put_text(img, desc[55:110], (rx1 + 24, ry1 + 124), scale=0.42, color=INK_MUTED)

#     rows = [
#         ("range", f"[V] Vocal Range: {profile.label}", COL_GREAT),
#         ("audio", f"[H] Audio Mode: {'Speaker-Safe (No Bleed)' if speaker_safe else 'Headphones (Full Band)'}", COL_PERFECT if speaker_safe else COL_SOLO),
#         ("oct", f"[O] Pitch Mode: {'Octave-Free (Any Voice)' if octave_free else 'Exact Octave'}", INK_BRIGHT),
#         ("fit", f"[F] Auto-Fit Key: {'ON (Center to Range)' if auto_fit else 'OFF (Original Key)'}", COL_GOLD if auto_fit else INK_MUTED),
#         ("tempo", f"[T] Practice Tempo: {tempo_scale:.2f}x", INK_BRIGHT),
#         ("demo", f"[D] Input Driver: {'Demo Singer' if demo_mode else 'Live Microphone'}", COL_CLOSE if demo_mode else COL_PERFECT),
#     ]
#     sy = ry1 + 154
#     for key_id, label, col in rows:
#         draw_round_rect(img, rx1 + 24, sy, rx2 - 24, sy + 52, PANEL_DARK, radius=8)
#         put_text(img, label, (rx1 + 40, sy + 33), scale=0.48, color=col, thickness=1)
#         hitboxes[f"toggle_{key_id}"] = (rx1 + 24, sy, rx2 - 24, sy + 52)
#         sy += 62

#     draw_round_rect(img, rx1 + 24, ry2 - 150, rx2 - 24, ry2 - 90, (55, 118, 62), radius=10)
#     put_text(img, "[ENTER]  START SINGING", ((rx1 + rx2) // 2, ry2 - 112), scale=0.72, color=INK_BRIGHT, thickness=2, align="center")
#     hitboxes["btn_start"] = (rx1 + 24, ry2 - 150, rx2 - 24, ry2 - 90)

#     draw_round_rect(img, rx1 + 24, ry2 - 76, rx2 - 24, ry2 - 22, (112, 82, 46), radius=10)
#     put_text(img, "[C]  MIC & BLEED CALIBRATION WIZARD", ((rx1 + rx2) // 2, ry2 - 42), scale=0.52, color=INK_BRIGHT, thickness=1, align="center")
#     hitboxes["btn_cal"] = (rx1 + 24, ry2 - 76, rx2 - 24, ry2 - 22)

#     put_text(img, "UP/DOWN: Select Song   |   ENTER: Start   |   C: Calibrate Mic   |   V/H/O/F/T/D: Toggle Settings   |   ESC: Quit", (W // 2, H - 28), scale=0.46, color=INK_DIM, align="center")
#     return img, hitboxes


# def render_calibration_frame(step: int, msg: str, sub: str, done_info: str = "") -> np.ndarray:
#     img = make_studio_gradient(W, H)
#     draw_round_rect(img, 240, 150, W - 240, H - 150, PANEL_BG, radius=18, alpha=0.96)
#     draw_round_rect(img, 240, 150, W - 240, H - 150, COL_GOLD, radius=18, thickness=2)

#     put_text(img, "3-STEP MIC & SPEAKER-BLEED CALIBRATION", (W // 2, 224), scale=0.88, color=COL_GOLD, thickness=2, align="center")
#     steps = ["1. Quiet Room Floor", "2. Speaker Bleed Gate", "3. Your Voice Center"]
#     sx = 310
#     for i, st in enumerate(steps, 1):
#         col = COL_PERFECT if i < step else (COL_GOLD if i == step else INK_DIM)
#         draw_round_rect(img, sx, 266, sx + 300, 314, PANEL_DARK, radius=8)
#         if i == step:
#             draw_round_rect(img, sx, 266, sx + 300, 314, COL_GOLD, radius=8, thickness=2)
#         put_text(img, st, (sx + 150, 297), scale=0.48, color=col, thickness=1, align="center")
#         sx += 340

#     put_text(img, msg, (W // 2, 410), scale=0.78, color=INK_BRIGHT, thickness=2, align="center")
#     put_text(img, sub, (W // 2, 460), scale=0.52, color=INK_MUTED, align="center")
#     if done_info:
#         put_text(img, done_info, (W // 2, 540), scale=0.54, color=COL_PERFECT, thickness=1, align="center")
#     put_text(img, "Press SPACE / ENTER to run current step   |   ESC to skip back", (W // 2, H - 200), scale=0.48, color=INK_DIM, align="center")
#     return img


# def render_loading_frame(title: str, detail: str) -> np.ndarray:
#     img = make_studio_gradient(W, H)
#     draw_round_rect(img, 360, 320, W - 360, H - 320, PANEL_BG, radius=16, alpha=0.96)
#     draw_round_rect(img, 360, 320, W - 360, H - 320, COL_GREAT, radius=16, thickness=2)
#     put_text(img, "SYNTHESIZING STUDIO BACKING TRACK...", (W // 2, 410), scale=0.78, color=COL_GREAT, thickness=2, align="center")
#     put_text(img, title, (W // 2, 465), scale=0.64, color=INK_BRIGHT, align="center")
#     put_text(img, detail, (W // 2, 515), scale=0.48, color=INK_MUTED, align="center")
#     return img


# def render_scorecard_frame(
#     song: VocalSong,
#     summ: Dict[str, Any],
# ) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
#     img = make_studio_gradient(W, H)
#     hitboxes: Dict[str, Tuple[int, int, int, int]] = {}

#     draw_round_rect(img, 180, 76, W - 180, H - 76, PANEL_BG, radius=18, alpha=0.96)
#     draw_round_rect(img, 180, 76, W - 180, H - 76, COL_GOLD, radius=18, thickness=2)

#     put_text(img, "PERFORMANCE SCORECARD", (W // 2, 138), scale=0.95, color=COL_GOLD, thickness=2, align="center")
#     put_text(img, f"{song.title}  ({song.key_label or 'C'} @ {song.bpm:.0f} BPM)", (W // 2, 174), scale=0.54, color=INK_MUTED, align="center")

#     grade = str(summ["grade"])
#     g_col = COL_PERFECT if grade in ("S+", "S", "A") else (COL_CLOSE if grade in ("B", "C") else INK_MUTED)
#     cv2.circle(img, (380, 320), 92, g_col, 4, cv2.LINE_AA)
#     put_text(img, grade, (380, 344), scale=2.2, color=g_col, thickness=4, align="center")
#     put_text(img, "GRADE", (380, 444), scale=0.46, color=INK_DIM, align="center")

#     metrics = [
#         ("TOTAL SCORE", f"{summ['score']:,}", COL_GOLD),
#         ("PITCH ACCURACY", f"{summ['accuracy_pct']:.1f}%", COL_PERFECT),
#         ("MEAN PITCH ERROR", f"{summ['mean_abs_cents']:.1f} cents", COL_GREAT),
#         ("PITCH STABILITY", f"{summ['stability_pct']:.1f}%", INK_BRIGHT),
#         ("BEST STREAK", f"{summ['best_combo']}x", COL_CLOSE),
#         ("VIBRATO FRAMES", f"{summ['vibrato_hits']}", COL_VIOLET),
#     ]
#     mx, my = 560, 232
#     for i, (lbl, val, col) in enumerate(metrics):
#         bx = mx + (i % 2) * 390
#         by = my + (i // 2) * 86
#         draw_round_rect(img, bx, by, bx + 360, by + 72, PANEL_DARK, radius=10)
#         put_text(img, lbl, (bx + 18, by + 26), scale=0.40, color=INK_DIM)
#         put_text(img, val, (bx + 18, by + 56), scale=0.68, color=col, thickness=2)

#     put_text(img, "SECTION BREAKDOWN", (240, 520), scale=0.50, color=INK_MUTED, thickness=1)
#     secs_show = summ.get("sections", [])[:5]
#     n_sc = max(1, len(secs_show))
#     card_gap = 18
#     avail_sec_w = (W - 240) - 240
#     card_w = min(265, (avail_sec_w - card_gap * (n_sc - 1)) // n_sc)
#     sx = 240
#     for s_item in secs_show:
#         draw_round_rect(img, sx, 538, sx + card_w, 636, PANEL_DARK, radius=10)
#         put_text(img, s_item["name"][: max(12, card_w // 14)], (sx + 14, 568), scale=0.45, color=INK_BRIGHT, thickness=1)
#         acc_s = s_item["accuracy_pct"]
#         put_text(img, f"{acc_s:.1f}%", (sx + 14, 610), scale=0.72, color=COL_PERFECT if acc_s >= 78 else COL_CLOSE, thickness=2)
#         sx += card_w + card_gap

#     draw_round_rect(img, 380, H - 168, 760, H - 104, (55, 118, 62), radius=10)
#     put_text(img, "[R / ENTER]  SING AGAIN", (570, H - 128), scale=0.62, color=INK_BRIGHT, thickness=2, align="center")
#     hitboxes["retry"] = (380, H - 168, 760, H - 104)

#     draw_round_rect(img, 840, H - 168, 1220, H - 104, (92, 72, 58), radius=10)
#     put_text(img, "[ESC]  SONG LOBBY", (1030, H - 128), scale=0.62, color=INK_BRIGHT, thickness=2, align="center")
#     hitboxes["lobby"] = (840, H - 168, 1220, H - 104)

#     return img, hitboxes


# # ==============================================================================
# # INTERACTIVE APPLICATION CONTROLLER
# # ==============================================================================

# class SingingTrainerApp:
#     def __init__(self, args: argparse.Namespace) -> None:
#         self.args = args
#         self.songs_dir = os.path.abspath(args.songs_dir)
#         self.catalog = discover_song_catalog(self.songs_dir)
#         self.selected_idx = 0
#         if args.song:
#             target_abs = os.path.abspath(args.song)
#             matched = [i for i, c in enumerate(self.catalog) if os.path.abspath(c["path"]) == target_abs]
#             if matched:
#                 self.selected_idx = matched[0]
#             elif os.path.exists(target_abs):
#                 s = VocalSongCompiler.compile(target_abs)
#                 self.catalog.insert(0, {
#                     "path": target_abs,
#                     "filename": os.path.basename(target_abs),
#                     "title": s.title,
#                     "artist": s.artist,
#                     "genre": s.genre,
#                     "difficulty": s.difficulty,
#                     "bpm": s.bpm,
#                     "key": s.key_label,
#                     "prefer_flats": s.prefer_flats,
#                     "duration_s": s.total_dur_s,
#                     "n_notes": len(s.notes),
#                     "has_vocal_solo": s.has_vocal_solo,
#                     "vocal_min_midi": s.vocal_min_midi,
#                     "vocal_max_midi": s.vocal_max_midi,
#                     "range_str": f"{midi_to_name(s.vocal_min_midi)}-{midi_to_name(s.vocal_max_midi)}",
#                     "description": s.description,
#                 })
#                 self.selected_idx = 0

#         self.range_key = args.range if args.range in VOCAL_RANGES else "auto"
#         self.speaker_safe = not args.headphones
#         self.octave_free = not args.exact_octave
#         self.tempo_scale = float(clamp(args.tempo, 0.65, 1.25))
#         self.auto_fit = bool(args.auto_fit)
#         self.demo_mode = bool(args.demo)
#         self.demo_skill = float(args.demo_skill)
#         self.backing_gain = float(args.backing_gain)

#         self.cal_noise_floor_rms: float = 0.0032
#         self.cal_bleed_ratio: float = 2.0

#         self._hitboxes: Dict[str, Tuple[int, int, int, int]] = {}
#         self._pending_click: Optional[Tuple[int, int]] = None
#         self._pending_dblclick: Optional[Tuple[int, int]] = None
#         self._window_closed: bool = False
#         self._window_shown: bool = False

#     def _on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
#         if event == cv2.EVENT_LBUTTONDOWN:
#             self._pending_click = (x, y)
#         elif event == cv2.EVENT_LBUTTONDBLCLK:
#             self._pending_dblclick = (x, y)

#     def _show(self, img: np.ndarray) -> None:
#         cv2.imshow(WIN_NAME, img)

#     def _poll(self, delay_ms: int = 16) -> Optional[str]:
#         res = _poll_key(delay_ms)
#         self._window_shown = True
#         return res

#     def _window_alive(self) -> bool:
#         if self._window_closed:
#             return False
#         if not self._window_shown:
#             return True
#         try:
#             if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
#                 self._window_closed = True
#                 return False
#         except Exception:
#             pass
#         return True

#     def _hit(self, x: int, y: int) -> Optional[str]:
#         for name, (x1, y1, x2, y2) in self._hitboxes.items():
#             if x1 <= x <= x2 and y1 <= y <= y2:
#                 return name
#         return None

#     def _build_session_objects(
#         self,
#         song_path: str,
#         transpose_st: int,
#         tempo_scale: float,
#     ) -> Tuple[VocalSong, SpeakerSafeBackingRenderer, np.ndarray, np.ndarray, YinPitchTracker, VocalPerformanceTracker]:
#         prof = VOCAL_RANGES[self.range_key]
#         raw_song = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=tempo_scale)
#         if self.auto_fit and transpose_st == 0 and self.range_key != "auto":
#             transpose_st = compute_auto_transpose(raw_song, prof)
#         song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=tempo_scale)

#         renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
#         audio, spec = renderer.render_backing(metronome=self.args.metronome)

#         tracker = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
#         tracker.set_speaker_safe(self.speaker_safe)
#         tracker.noise_floor_rms = self.cal_noise_floor_rms
#         tracker.bleed_ratio = self.cal_bleed_ratio

#         perf = VocalPerformanceTracker(song, octave_free=self.octave_free)
#         return song, renderer, audio, spec, tracker, perf

#     def _run_calibration_wizard(self, existing_sess: Optional[AudioSession] = None) -> None:
#         own_sess = False
#         sess = existing_sess
#         if sess is None:
#             if not self.catalog:
#                 return
#             item = self.catalog[self.selected_idx]
#             self._show(render_loading_frame(item["title"], "Preparing calibration audio..."))
#             self._poll(1)
#             song, _, audio, _, tr, perf = self._build_session_objects(item["path"], 0, 1.0)
#             sess = AudioSession(song, audio, tr, perf, backing_gain=self.backing_gain, demo_mode=self.demo_mode, demo_skill=self.demo_skill)
#             sess.paused = True
#             sess.start()
#             own_sess = True

#         was_paused = sess.paused
#         sess.paused = True
#         step = 1
#         done_info = ""

#         try:
#             while self._window_alive() and step <= 3:
#                 if step == 1:
#                     msg = "Stay quiet for 1.2 seconds..."
#                     sub = "Measuring room ambient noise floor."
#                 elif step == 2:
#                     if self.speaker_safe:
#                         msg = "Stay quiet while speakers play a short groove..."
#                         sub = "Measuring speaker-to-mic acoustic bleed."
#                     else:
#                         msg = "Headphones mode active - speaker bleed check optional"
#                         sub = "Press SPACE to skip."
#                 else:
#                     msg = "Sing a comfortable 'Ahhh' note for 1.5 seconds..."
#                     sub = "Finding your natural vocal center & best range profile."

#                 self._show(render_calibration_frame(step, msg, sub, done_info))
#                 key = self._poll(30)
#                 if key == "ESC":
#                     break
#                 if key in ("ENTER", "SPACE"):
#                     self._show(render_calibration_frame(step, "Measuring... please hold steady", sub, done_info))
#                     self._poll(1)
#                     if step == 1:
#                         res = sess.run_calibration_step("noise", 1.2)
#                         if res.get("ok"):
#                             self.cal_noise_floor_rms = float(res["noise_floor_rms"])
#                             done_info = f"Noise floor calibrated: {self.cal_noise_floor_rms:.4f}"
#                             step = 2
#                         else:
#                             done_info = str(res.get("reason", "Retry noise calibration"))
#                     elif step == 2:
#                         if not self.speaker_safe:
#                             done_info = "Headphones mode: bleed gate disabled."
#                             step = 3
#                         else:
#                             res = sess.run_calibration_step("bleed", 1.2)
#                             if res.get("ok"):
#                                 self.cal_bleed_ratio = float(res["bleed_ratio"])
#                                 done_info = f"Bleed gate calibrated: {self.cal_bleed_ratio:.2f}x"
#                                 step = 3
#                             else:
#                                 done_info = str(res.get("reason", "Retry bleed calibration"))
#                     elif step == 3:
#                         res = sess.run_calibration_step("voice", 1.5)
#                         if res.get("ok"):
#                             rec = str(res["recommended_range"])
#                             self.range_key = rec
#                             prof = VOCAL_RANGES[rec]
#                             sess.pitch_tracker.set_range(prof.fmin_hz, prof.fmax_hz)
#                             done_info = f"Detected {res['center_note']} -> Range set to {prof.label}"
#                             self._show(render_calibration_frame(3, "Calibration Complete!", "All thresholds applied.", done_info))
#                             self._poll(1050)
#                             step = 4
#                         else:
#                             done_info = str(res.get("reason", "Keep singing steadily"))
#         finally:
#             if own_sess:
#                 sess.stop()
#             else:
#                 sess.paused = was_paused

#     def _play_song_session(self, song_path: str) -> str:
#         item_title = os.path.basename(song_path)
#         for c in self.catalog:
#             if os.path.abspath(c["path"]) == os.path.abspath(song_path):
#                 item_title = c["title"]
#                 break

#         self._show(render_loading_frame(item_title, "Synthesizing register-isolated backing track with synth.py..."))
#         self._poll(1)

#         transpose_st = 0
#         song, renderer, audio, spec, tracker, perf = self._build_session_objects(song_path, transpose_st, self.tempo_scale)
#         transpose_st = song.transpose_st

#         arena = SingingArenaRenderer(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free)
#         sess = AudioSession(
#             song, audio, tracker, perf,
#             backing_gain=self.backing_gain,
#             demo_mode=self.demo_mode,
#             demo_skill=self.demo_skill,
#         )
#         backend_name = sess.start()
#         loop_bar_idx: Optional[int] = None

#         try:
#             while self._window_alive():
#                 t_now = sess.current_time_s
#                 fps_idx = min(len(spec) - 1, max(0, int(round(t_now * 30.0)))) if len(spec) else 0
#                 spec_row = spec[fps_idx] if len(spec) else None

#                 pf = _safe_get_last_frame(tracker)
#                 ev = _safe_get_last_eval(sess)
#                 snap = _safe_perf_snapshot(perf)

#                 frame = arena.render_frame(
#                     t_now, perf, ev, spec_row,
#                     mic_rms=getattr(pf, "rms", 0.0),
#                     bleed_blocked=getattr(pf, "bleed_blocked", False),
#                     vib_hz=snap["last_vibrato_hz"],
#                     vib_cents=snap["last_vibrato_cents"],
#                     paused=sess.paused,
#                     loop_bar_idx=loop_bar_idx,
#                     backend_name=backend_name,
#                 )
#                 self._show(frame)

#                 if self._pending_click is not None:
#                     cx, cy = self._pending_click
#                     self._pending_click = None
#                     px1, py1, px2, py2 = PROG_BAR
#                     if px1 <= cx <= px2 and (py1 - 12) <= cy <= (py2 + 12):
#                         u = clamp((cx - px1) / max(1, px2 - px1), 0.0, 1.0)
#                         sess.seek(u * song.total_dur_s)

#                 key = self._poll(16)
#                 if sess.finished:
#                     break
#                 if key is None:
#                     continue

#                 if key == "ESC":
#                     return "lobby"

#                 if key == "SPACE":
#                     p = sess.toggle_pause()
#                     arena.push_toast("Paused" if p else "Playing")

#                 elif key in ("r", "R"):
#                     was_p = sess.paused
#                     sess.paused = True
#                     preview = renderer.render_phrase_preview(max(0.0, t_now - 0.1), duration_s=4.5)
#                     sess.play_preview(preview)
#                     arena.push_toast("Playing Electric Piano melody guide...")
#                     sess.paused = was_p

#                 elif key in ("l", "L"):
#                     if loop_bar_idx is not None:
#                         loop_bar_idx = None
#                         sess.loop_range = None
#                         arena.push_toast("Bar loop cleared")
#                     else:
#                         b = perf.active_bar_at(t_now)
#                         if b is not None:
#                             loop_bar_idx = b.bar_idx
#                             sess.loop_range = (int(b.t0 * SR), int(b.t1 * SR))
#                             arena.push_toast(f"Looping Bar {b.bar_num}")

#                 elif key in ("o", "O"):
#                     self.octave_free = not self.octave_free
#                     _safe_set_octave_free(perf, self.octave_free)
#                     arena.octave_free = self.octave_free
#                     arena.push_toast(f"Pitch Mode: {'Octave-Free' if self.octave_free else 'Exact Octave'}")

#                 elif key in ("h", "H"):
#                     was_p = sess.paused
#                     sess.paused = True
#                     try:
#                         self.speaker_safe = not self.speaker_safe
#                         tracker.set_speaker_safe(self.speaker_safe)
#                         self._show(render_loading_frame(song.title, "Switching mix profile..."))
#                         self._poll(1)
#                         renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES[self.range_key], speaker_safe=self.speaker_safe)
#                         audio, spec = renderer.render_backing(metronome=self.args.metronome)
#                         sess.set_backing_audio(song, audio, reset_pos=False)
#                         arena.set_song(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free, preserve_view=True)
#                         arena.push_toast("Mix: " + ("Speaker-Safe" if self.speaker_safe else "Headphones"))
#                     finally:
#                         sess.paused = was_p

#                 elif key in ("v", "V"):
#                     idx_r = RANGE_ORDER.index(self.range_key)
#                     self.range_key = RANGE_ORDER[(idx_r + 1) % len(RANGE_ORDER)]
#                     prof = VOCAL_RANGES[self.range_key]
#                     tracker.set_range(prof.fmin_hz, prof.fmax_hz)
#                     arena.set_song(song, prof, self.speaker_safe, self.octave_free, preserve_view=True)
#                     arena.push_toast(f"Range: {prof.label}")

#                 elif key in ("+", "=", "-", "_", "f", "F"):
#                     was_p = sess.paused
#                     sess.paused = True
#                     try:
#                         prev_tr = transpose_st
#                         if key in ("+", "="):
#                             transpose_st = int(clamp(transpose_st + 1, -12, 12))
#                         elif key in ("-", "_"):
#                             transpose_st = int(clamp(transpose_st - 1, -12, 12))
#                         else:
#                             base_s = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=self.tempo_scale)
#                             transpose_st = compute_auto_transpose(base_s, VOCAL_RANGES[self.range_key])
#                         self._show(render_loading_frame(song.title, f"Transposing {transpose_st:+d} semitones..."))
#                         self._poll(1)
#                         song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=self.tempo_scale)
#                         renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES[self.range_key], speaker_safe=self.speaker_safe)
#                         audio, spec = renderer.render_backing(metronome=self.args.metronome)
#                         tracker.reset_buffers()
#                         if hasattr(perf, "on_transpose"):
#                             perf.on_transpose(transpose_st - prev_tr)
#                         sess.set_backing_audio(song, audio, reset_pos=False)
#                         arena.set_song(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free)
#                         arena.push_toast(f"Key transposed: {transpose_st:+d} semitones")
#                     finally:
#                         sess.paused = was_p

#                 elif key in ("t", "T"):
#                     was_p = sess.paused
#                     sess.paused = True
#                     try:
#                         for nxt_t in (1.0, 0.85, 0.75):
#                             if abs(self.tempo_scale - nxt_t) < 0.04:
#                                 idx_t = (1.0, 0.85, 0.75).index(nxt_t)
#                                 self.tempo_scale = (1.0, 0.85, 0.75)[(idx_t + 1) % 3]
#                                 break
#                         else:
#                             self.tempo_scale = 1.0
#                         self._show(render_loading_frame(song.title, f"Rendering {self.tempo_scale:.2f}x practice tempo..."))
#                         self._poll(1)
#                         song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=self.tempo_scale)
#                         renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES[self.range_key], speaker_safe=self.speaker_safe)
#                         audio, spec = renderer.render_backing(metronome=self.args.metronome)
#                         loop_bar_idx = None
#                         sess.loop_range = None
#                         tracker.reset_buffers()
#                         sess.set_backing_audio(song, audio, reset_pos=True)
#                         arena.set_song(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free)
#                         arena.push_toast(f"Tempo: {self.tempo_scale:.2f}x")
#                     finally:
#                         sess.paused = was_p

#                 elif key in ("c", "C"):
#                     self._run_calibration_wizard(sess)
#                     arena.set_song(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free)

#                 elif key in ("LEFT", "["):
#                     sess.seek(max(0.0, t_now - 4.0))
#                 elif key in ("RIGHT", "]"):
#                     sess.seek(min(song.total_dur_s - 0.5, t_now + 4.0))
#         finally:
#             sess.stop()

#         if not self._window_alive():
#             return "quit"

#         summ = perf.summary()
#         while self._window_alive():
#             sc_img, self._hitboxes = render_scorecard_frame(song, summ)
#             self._show(sc_img)
#             if self._pending_click is not None:
#                 cx, cy = self._pending_click
#                 self._pending_click = None
#                 btn = self._hit(cx, cy)
#                 if btn == "retry":
#                     return "retry"
#                 if btn == "lobby":
#                     return "lobby"
#             key = self._poll(30)
#             if key in ("ESC", "l", "L"):
#                 return "lobby"
#             if key in ("ENTER", "r", "R"):
#                 return "retry"
#         return "quit"

#     def run_interactive(self) -> None:
#         if not self.catalog:
#             print(f"[ERROR] No valid song JSON files found in {self.songs_dir}")
#             print("Run `python3 generate_songs.py` first to create the 5 preloaded songs.")
#             return

#         cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
#         cv2.resizeWindow(WIN_NAME, W, H)
#         cv2.setMouseCallback(WIN_NAME, self._on_mouse)

#         if self.args.song:
#             while self._window_alive():
#                 act = self._play_song_session(self.catalog[self.selected_idx]["path"])
#                 if act != "retry":
#                     break

#         try:
#             while self._window_alive():
#                 lobby_img, self._hitboxes = render_lobby_frame(
#                     self.catalog,
#                     self.selected_idx,
#                     self.range_key,
#                     self.speaker_safe,
#                     self.octave_free,
#                     self.tempo_scale,
#                     self.auto_fit,
#                     self.demo_mode,
#                 )
#                 self._show(lobby_img)

#                 if self._pending_dblclick is not None:
#                     dx, dy = self._pending_dblclick
#                     self._pending_dblclick = None
#                     dhit = self._hit(dx, dy)
#                     if dhit is not None and dhit.startswith("song_"):
#                         self.selected_idx = int(dhit.split("_")[1])
#                         while self._window_alive():
#                             act = self._play_song_session(self.catalog[self.selected_idx]["path"])
#                             if act != "retry":
#                                 break
#                         continue

#                 if self._pending_click is not None:
#                     cx, cy = self._pending_click
#                     self._pending_click = None
#                     hit = self._hit(cx, cy)
#                     if hit is not None:
#                         if hit.startswith("song_"):
#                             self.selected_idx = int(hit.split("_")[1])
#                         elif hit == "toggle_range":
#                             self.range_key = RANGE_ORDER[(RANGE_ORDER.index(self.range_key) + 1) % len(RANGE_ORDER)]
#                         elif hit == "toggle_audio":
#                             self.speaker_safe = not self.speaker_safe
#                         elif hit == "toggle_oct":
#                             self.octave_free = not self.octave_free
#                         elif hit == "toggle_fit":
#                             self.auto_fit = not self.auto_fit
#                         elif hit == "toggle_tempo":
#                             self.tempo_scale = {1.0: 0.85, 0.85: 0.75, 0.75: 1.0}.get(round(self.tempo_scale, 2), 1.0)
#                         elif hit == "toggle_demo":
#                             self.demo_mode = not self.demo_mode
#                         elif hit == "btn_cal":
#                             self._run_calibration_wizard(None)
#                         elif hit == "btn_start":
#                             while self._window_alive():
#                                 act = self._play_song_session(self.catalog[self.selected_idx]["path"])
#                                 if act != "retry":
#                                     break

#                 key = self._poll(30)
#                 if key is None:
#                     continue
#                 if key == "ESC":
#                     break
#                 elif key in ("UP", "w", "W"):
#                     self.selected_idx = (self.selected_idx - 1) % len(self.catalog)
#                 elif key in ("DOWN", "s", "S"):
#                     self.selected_idx = (self.selected_idx + 1) % len(self.catalog)
#                 elif key in ("v", "V"):
#                     self.range_key = RANGE_ORDER[(RANGE_ORDER.index(self.range_key) + 1) % len(RANGE_ORDER)]
#                 elif key in ("h", "H"):
#                     self.speaker_safe = not self.speaker_safe
#                 elif key in ("o", "O"):
#                     self.octave_free = not self.octave_free
#                 elif key in ("f", "F"):
#                     self.auto_fit = not self.auto_fit
#                 elif key in ("t", "T"):
#                     self.tempo_scale = {1.0: 0.85, 0.85: 0.75, 0.75: 1.0}.get(round(self.tempo_scale, 2), 1.0)
#                 elif key in ("d", "D"):
#                     self.demo_mode = not self.demo_mode
#                 elif key in ("c", "C"):
#                     self._run_calibration_wizard(None)
#                 elif key in ("ENTER", "SPACE"):
#                     while self._window_alive():
#                         act = self._play_song_session(self.catalog[self.selected_idx]["path"])
#                         if act != "retry":
#                             break
#         finally:
#             cv2.destroyAllWindows()


# # ==============================================================================
# # HEADLESS VALIDATION, SNAPSHOT & DEMO VIDEO CLI
# # ==============================================================================

# def _resolve_song_path(args: argparse.Namespace) -> str:
#     if args.song:
#         return os.path.abspath(args.song)
#     cat = discover_song_catalog(os.path.abspath(args.songs_dir))
#     if not cat:
#         raise FileNotFoundError(f"No song JSONs found in {args.songs_dir}")
#     return cat[0]["path"]


# def render_snapshot(args: argparse.Namespace) -> None:
#     song_path = _resolve_song_path(args)
#     prof = VOCAL_RANGES[args.range if args.range in VOCAL_RANGES else "auto"]
#     song = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=args.tempo)
#     if args.auto_fit and prof.key != "auto":
#         song = VocalSongCompiler.compile(song_path, transpose_st=compute_auto_transpose(song, prof), tempo_scale=args.tempo)

#     renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=not args.headphones)
#     audio, spec = renderer.render_backing()
#     tr = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
#     tr.set_speaker_safe(not args.headphones)
#     perf = VocalPerformanceTracker(song, octave_free=not args.exact_octave)
#     sess = AudioSession(song, audio, tr, perf, demo_mode=True, demo_skill=args.demo_skill)

#     t_snap = float(clamp(args.t, 0.0, max(0.2, song.total_dur_s - 0.1)))
#     t_start = max(0.0, t_snap - 3.0)
#     sess.seek(t_start)
#     n_blocks = int(((t_snap - t_start) * SR) // 512)
#     for _ in range(n_blocks):
#         blk, idx0 = sess._pull_output_block(512)
#         ref_m = 0.5 * (blk[:, 0] + blk[:, 1])
#         mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
#         sess._push_mic_and_ref(mic_s, ref_m, idx0)

#     arena = SingingArenaRenderer(song, prof, not args.headphones, not args.exact_octave)
#     fps_idx = min(len(spec) - 1, max(0, int(round(sess.current_time_s * 30.0))))
#     pf = _safe_get_last_frame(tr)
#     snap = _safe_perf_snapshot(perf)
#     img = arena.render_frame(
#         sess.current_time_s, perf, _safe_get_last_eval(sess), spec[fps_idx],
#         mic_rms=getattr(pf, "rms", 0.0),
#         bleed_blocked=getattr(pf, "bleed_blocked", False),
#         vib_hz=snap["last_vibrato_hz"],
#         vib_cents=snap["last_vibrato_cents"],
#         backend_name="Offline Snapshot",
#     )
#     cv2.imwrite(args.snapshot, img)
#     print(f"Saved snapshot -> {args.snapshot} (t={sess.current_time_s:.2f}s, score={snap['total_score']})")


# def render_demo_video(args: argparse.Namespace) -> None:
#     song_path = _resolve_song_path(args)
#     prof = VOCAL_RANGES[args.range if args.range in VOCAL_RANGES else "auto"]
#     song = VocalSongCompiler.compile(song_path, tempo_scale=args.tempo)
#     if args.auto_fit and prof.key != "auto":
#         song = VocalSongCompiler.compile(song_path, transpose_st=compute_auto_transpose(song, prof), tempo_scale=args.tempo)
#     renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=not args.headphones)
#     audio, spec = renderer.render_backing()

#     tr = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
#     tr.set_speaker_safe(not args.headphones)
#     perf = VocalPerformanceTracker(song, octave_free=not args.exact_octave)
#     sess = AudioSession(song, audio, tr, perf, demo_mode=True, demo_skill=args.demo_skill)
#     arena = SingingArenaRenderer(song, prof, not args.headphones, not args.exact_octave)

#     fps = 30
#     dur_s = min(song.total_dur_s, float(args.dur))
#     n_frames = int(round(dur_s * fps))
#     out_path = args.render_demo_video
#     fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#     vw = cv2.VideoWriter(out_path, fourcc, float(fps), (W, H))
#     if not vw.isOpened():
#         raise RuntimeError(f"Could not open VideoWriter for {out_path}")

#     mix_out: List[np.ndarray] = []
#     acc = 0
#     try:
#         for f_i in range(n_frames):
#             target_samp = int(round((f_i + 1) * SR / float(fps)))
#             while acc < target_samp:
#                 blk, idx0 = sess._pull_output_block(512)
#                 ref_m = 0.5 * (blk[:, 0] + blk[:, 1])
#                 mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
#                 sess._push_mic_and_ref(mic_s, ref_m, idx0)
#                 mix_out.append(np.clip(blk + np.column_stack((mic_s, mic_s)) * 1.25, -0.98, 0.98))
#                 acc += 512
#             t_cur = min(song.total_dur_s, f_i / float(fps))
#             s_idx = min(len(spec) - 1, f_i)
#             pf = _safe_get_last_frame(tr)
#             snap = _safe_perf_snapshot(perf)
#             frame = arena.render_frame(
#                 t_cur, perf, _safe_get_last_eval(sess), spec[s_idx],
#                 mic_rms=getattr(pf, "rms", 0.0),
#                 bleed_blocked=getattr(pf, "bleed_blocked", False),
#                 vib_hz=snap["last_vibrato_hz"],
#                 vib_cents=snap["last_vibrato_cents"],
#                 backend_name="Demo Video Render",
#             )
#             vw.write(frame)
#     finally:
#         vw.release()

#     wav_path = os.path.splitext(out_path)[0] + "_audio.wav"
#     if mix_out:
#         full_a = np.concatenate(mix_out, axis=0)[: int(round(dur_s * SR))]
#         _save_stereo_wav(wav_path, full_a, SR)
#     summ = perf.summary()
#     print(f"Rendered {n_frames} frames -> {out_path} (+ {wav_path}) | Score={summ['score']} Acc={summ['accuracy_pct']:.1f}% Grade={summ['grade']}")


# def parse_args() -> argparse.Namespace:
#     p = argparse.ArgumentParser(description="Interactive OpenCV Singing & Vocal Solo Coach")
#     p.add_argument("song", nargs="?", default=None, help="Optional path to .json song chart")
#     p.add_argument("--songs-dir", default="songs", help="Directory containing preloaded .json songs")
#     p.add_argument("--range", default="auto", choices=list(RANGE_ORDER), help="Vocal range profile")
#     p.add_argument("--headphones", action="store_true", help="Disable speaker-safe isolation & enable full-band mix")
#     p.add_argument("--exact-octave", action="store_true", help="Require exact octave matching")
#     p.add_argument("--auto-fit", action="store_true", help="Auto-transpose song to vocal range")
#     p.add_argument("--tempo", type=float, default=1.0, help="Practice tempo scale (e.g. 0.85)")
#     p.add_argument("--backing-gain", type=float, default=0.55, help="Backing playback gain")
#     p.add_argument("--metronome", action="store_true", help="Add subtle metronome clicks on every beat")
#     p.add_argument("--demo", action="store_true", help="Run with simulated singing driver")
#     p.add_argument("--demo-skill", type=float, default=0.90, help="Demo singer pitch accuracy (0.2..1.0)")
#     p.add_argument("--validate", action="store_true", help="Validate songs & DSP self-test, then exit")
#     p.add_argument("--snapshot", default=None, help="Render a single PNG frame at --t and exit")
#     p.add_argument("--t", type=float, default=12.0, help="Timestamp for --snapshot")
#     p.add_argument("--render-demo-video", default=None, help="Render an offline MP4 + WAV demo and exit")
#     p.add_argument("--dur", type=float, default=12.0, help="Duration in seconds for --render-demo-video")
#     return p.parse_args()


# def main() -> None:
#     args = parse_args()
#     if args.validate:
#         vtl.run_self_test()
#         cat = discover_song_catalog(os.path.abspath(args.songs_dir))
#         print(f"Discovered {len(cat)} songs in {args.songs_dir}:")
#         for c in cat:
#             print(f"  - {c['filename']}: {c['title']} ({c['bpm']:.0f} BPM, {c['n_notes']} notes, range {c['range_str']})")
#         return

#     if args.snapshot is not None:
#         render_snapshot(args)
#         return

#     if args.render_demo_video is not None:
#         render_demo_video(args)
#         return

#     SingingTrainerApp(args).run_interactive()


# if __name__ == "__main__":
#     main()



#!/usr/bin/env python3
"""
SINGING_TRAINER.PY — Interactive OpenCV Singing & Vocal Solo Coach
==================================================================
Built on top of vocal_trainer_lib.py + synth.py with zero-pre-render
real-time streaming backing audio.
"""

from __future__ import annotations

import argparse
import bisect
import math
import os
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import vocal_trainer_lib as vtl
from vocal_trainer_lib import (
    AudioSession,
    RANGE_ORDER,
    RealtimeBackingEngine,
    SR,
    SpeakerSafeBackingRenderer,
    VOCAL_RANGES,
    VocalPerformanceTracker,
    VocalRangeProfile,
    VocalSong,
    VocalSongCompiler,
    YinPitchTracker,
    classify_register,
    compute_auto_transpose,
    discover_song_catalog,
    midi_to_freq,
    midi_to_name,
    pc_name,
)

W, H = 1600, 900
WIN_NAME = "Vocal Studio Coach — Singing & Vocal Solo Trainer"

HWY_BOX = (22, 82, 1228, 610)
SIDE_BOX = (1244, 82, 1578, 610)
LYRIC_BOX = (22, 624, 1578, 826)
PROG_BAR = (22, 842, 1578, 856)

BG_TOP = (30, 22, 18)
BG_BOT = (16, 12, 10)
PANEL_BG = (38, 29, 25)
PANEL_DARK = (26, 20, 17)
PANEL_BORDER = (78, 64, 56)

INK_BRIGHT = (248, 245, 240)
INK_MUTED = (175, 168, 162)
INK_DIM = (118, 112, 108)

COL_PERFECT = (130, 232, 95)
COL_GREAT = (245, 208, 70)
COL_CLOSE = (75, 195, 250)
COL_OFF = (96, 106, 245)
COL_GOLD = (80, 210, 255)
COL_VIOLET = (242, 130, 195)
COL_SOLO = (255, 168, 110)


# ==============================================================================
# DEFENSIVE ADAPTERS
# ==============================================================================

def _safe_get_last_frame(tracker: Any) -> Any:
    if hasattr(tracker, "get_last_frame"):
        return tracker.get_last_frame()
    if hasattr(tracker, "last_frame"):
        return tracker.last_frame
    return vtl.PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)


def _safe_get_last_eval(sess: Any) -> Dict[str, Any]:
    if hasattr(sess, "get_last_eval"):
        return sess.get_last_eval()
    if hasattr(sess, "last_eval"):
        return dict(sess.last_eval)
    return {
        "target_note": None, "target_midi": None, "cents_err": 0.0,
        "tier": "unvoiced", "effective_midi": 0.0, "raw_midi": 0.0,
        "octave_shift": 0, "improv_role": "",
    }


def _safe_perf_snapshot(perf: Any) -> Dict[str, Any]:
    if hasattr(perf, "snapshot"):
        return perf.snapshot()
    trail = list(getattr(perf, "trail", []))
    popups = list(getattr(perf, "popups", []))
    summ = perf.summary() if hasattr(perf, "summary") else {}
    return {
        "trail": trail,
        "popups": popups,
        "summary": summ,
        "total_score": getattr(perf, "total_score", 0),
        "combo": getattr(perf, "combo", 0),
        "last_vibrato_hz": getattr(perf, "last_vibrato_hz", 0.0),
        "last_vibrato_cents": getattr(perf, "last_vibrato_cents", 0.0),
    }


def _safe_set_octave_free(perf: Any, enabled: bool) -> None:
    if hasattr(perf, "set_octave_free"):
        perf.set_octave_free(enabled)
    else:
        perf.octave_free = enabled


# ==============================================================================
# DRAWING, INPUT & GEOMETRY UTILITIES
# ==============================================================================

def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def hex_to_bgr(hx: str, default: Tuple[int, int, int] = (245, 195, 65)) -> Tuple[int, int, int]:
    s = hx.strip().lstrip("#")
    if len(s) != 6:
        return default
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return default


def blend_bgr(
    c1: Tuple[int, int, int],
    c2: Tuple[int, int, int],
    alpha: float,
) -> Tuple[int, int, int]:
    a = clamp(alpha, 0.0, 1.0)
    return (
        int(round(c1[0] * (1.0 - a) + c2[0] * a)),
        int(round(c1[1] * (1.0 - a) + c2[1] * a)),
        int(round(c1[2] * (1.0 - a) + c2[2] * a)),
    )


def contrast_ink(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    lum = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
    return (20, 18, 18) if lum > 152 else (246, 245, 242)


def sanitize_ascii(text: str) -> str:
    rep = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u266a": "*",
        "\u266b": "*", "\u00b7": "-", "\u2022": "-",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def tier_color(tier: str) -> Tuple[int, int, int]:
    if tier == "perfect":
        return COL_PERFECT
    if tier == "great":
        return COL_GREAT
    if tier == "close":
        return COL_CLOSE
    if tier == "off":
        return COL_OFF
    return INK_DIM


def draw_round_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    radius: int = 10,
    thickness: int = -1,
    alpha: float = 1.0,
) -> None:
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    def _paint(target: np.ndarray) -> None:
        if r <= 1:
            cv2.rectangle(target, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            return
        if thickness < 0:
            cv2.rectangle(target, (x1 + r, y1), (x2 - r, y2), color, -1)
            cv2.rectangle(target, (x1, y1 + r), (x2, y2 - r), color, -1)
            for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
                cv2.circle(target, (cx, cy), r, color, -1, cv2.LINE_AA)
        else:
            cv2.line(target, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
            cv2.line(target, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
            cv2.line(target, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
            cv2.line(target, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
            cv2.ellipse(target, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(target, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(target, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
            cv2.ellipse(target, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)

    if alpha >= 0.999:
        _paint(img)
    elif alpha > 0.01:
        px1, py1 = max(0, x1 - 2), max(0, y1 - 2)
        px2, py2 = min(img.shape[1], x2 + 2), min(img.shape[0], y2 + 2)
        if px2 > px1 and py2 > py1:
            roi = img[py1:py2, px1:px2]
            overlay = roi.copy()
            if r <= 1:
                cv2.rectangle(overlay, (x1 - px1, y1 - py1), (x2 - px1, y2 - py1), color, thickness, cv2.LINE_AA)
            else:
                draw_round_rect(overlay, x1 - px1, y1 - py1, x2 - px1, y2 - py1, color, r, thickness, 1.0)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def put_text(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = 0.6,
    color: Tuple[int, int, int] = INK_BRIGHT,
    thickness: int = 1,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
    align: str = "left",
    shadow: bool = True,
) -> Tuple[int, int]:
    txt = sanitize_ascii(str(text))
    if not txt:
        return 0, 0
    (tw, th), _ = cv2.getTextSize(txt, font, scale, thickness)
    x, y = int(pos[0]), int(pos[1])
    if align == "center":
        x -= tw // 2
    elif align == "right":
        x -= tw
    if shadow:
        cv2.putText(img, txt, (x + 1, y + 1), font, scale, (10, 8, 8), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return tw, th


def make_studio_gradient(w: int = W, h: int = H) -> np.ndarray:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(BG_TOP, dtype=np.float32)[None, None, :]
    bot = np.array(BG_BOT, dtype=np.float32)[None, None, :]
    bg = (top * (1.0 - y) + bot * y).astype(np.uint8)
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    cx, cy = int(w * 0.40), int(h * 0.38)
    yy, xx = np.ogrid[:h, :w]
    dist2 = ((xx - cx) / 560.0) ** 2 + ((yy - cy) / 340.0) ** 2
    glow = np.exp(-dist2 * 1.4)[:, :, None] * 18.0
    bg = np.clip(bg.astype(np.float32) + glow, 0, 255).astype(np.uint8)
    return bg


def _save_stereo_wav(path: str, audio: np.ndarray, sr: int = SR) -> None:
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 1:
        arr = np.column_stack((arr, arr))
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _poll_key(delay_ms: int = 16) -> Optional[str]:
    raw = cv2.waitKeyEx(delay_ms)
    if raw < 0:
        return None
    low16 = raw & 0xFFFF
    if raw in (63232, 65362, 2490368) or low16 in (63232, 65362):
        return "UP"
    if raw in (63233, 65364, 2621440) or low16 in (63233, 65364):
        return "DOWN"
    if raw in (63234, 65361, 2424832) or low16 in (63234, 65361):
        return "LEFT"
    if raw in (63235, 65363, 2555904) or low16 in (63235, 65363):
        return "RIGHT"
    if raw in (10, 13, 141):
        return "ENTER"
    k = raw & 0xFF
    if k == 255:
        return None
    if k == 27:
        return "ESC"
    if k in (10, 13):
        return "ENTER"
    if k == 32:
        return "SPACE"
    if 32 < k < 127:
        return chr(k)
    return None


# ==============================================================================
# SINGING ARENA RENDERER
# ==============================================================================

class SingingArenaRenderer:
    def __init__(
        self,
        song: VocalSong,
        profile: VocalRangeProfile,
        speaker_safe: bool = True,
        octave_free: bool = True,
    ) -> None:
        self.song = song
        self.profile = profile
        self.speaker_safe = speaker_safe
        self.octave_free = octave_free
        self.bg_template = make_studio_gradient(W, H)

        self.window_past_s = 1.6
        self.window_future_s = 4.6
        self.midi_span = 19.0
        self._center_midi = self._initial_center()
        self._rta_smooth = np.zeros(16, dtype=np.float32)
        self._status_toast: Tuple[str, float] = ("", 0.0)

    def set_song(
        self,
        song: VocalSong,
        profile: VocalRangeProfile,
        speaker_safe: bool,
        octave_free: bool,
        preserve_view: bool = False,
    ) -> None:
        self.song = song
        self.profile = profile
        self.speaker_safe = speaker_safe
        self.octave_free = octave_free
        if not preserve_view:
            self._center_midi = self._initial_center()

    def push_toast(self, msg: str, duration_s: float = 2.4) -> None:
        self._status_toast = (msg, time.time() + duration_s)

    def _initial_center(self) -> float:
        if self.song.notes:
            return 0.5 * (self.song.vocal_min_midi + self.song.vocal_max_midi)
        return 0.5 * (self.profile.min_midi + self.profile.max_midi)

    def _compute_target_center(self, t: float) -> float:
        t0 = t - 0.8
        t1 = t + 4.0
        idx0 = max(0, bisect.bisect_left(self.song.note_t0s, t0) - 1)
        vals: List[float] = []
        for idx in range(idx0, len(self.song.notes)):
            vn = self.song.notes[idx]
            if vn.t0 > t1:
                break
            if vn.t1 >= t0:
                vals.append(vn.midi)
        if vals:
            tgt = float(np.median(vals))
            self._center_midi = lerp(self._center_midi, tgt, 0.10)
        return self._center_midi

    def _midi_to_y(self, midi: float, center_m: float, y1: int, y2: int) -> int:
        pad = 36
        usable = max(40, (y2 - y1) - 2 * pad)
        norm = (midi - (center_m - self.midi_span * 0.5)) / self.midi_span
        return int(round((y2 - pad) - norm * usable))

    def _time_to_x(self, t_evt: float, t_now: float, x1: int, x2: int) -> int:
        left_pad = 68
        usable = max(100, (x2 - x1) - left_pad)
        tot_w = self.window_past_s + self.window_future_s
        u = (t_evt - (t_now - self.window_past_s)) / tot_w
        return int(round(x1 + left_pad + u * usable))

    def render_frame(
        self,
        t: float,
        perf: VocalPerformanceTracker,
        last_eval: Dict[str, Any],
        spec_row: Optional[np.ndarray],
        mic_rms: float = 0.0,
        bleed_blocked: bool = False,
        vib_hz: float = 0.0,
        vib_cents: float = 0.0,
        paused: bool = False,
        loop_bar_idx: Optional[int] = None,
        backend_name: str = "",
    ) -> np.ndarray:
        frame = self.bg_template.copy()
        song = self.song

        snap = _safe_perf_snapshot(perf)
        trail_pts = snap["trail"]
        popups = snap["popups"]
        summ = snap["summary"]
        total_score = snap["total_score"]
        combo = snap["combo"]

        bar = perf.active_bar_at(t)
        slot = perf.active_slot_at(t)
        sec = song.sections[bar.sec_idx] if bar is not None else song.sections[0]
        sec_col = hex_to_bgr(sec.color_hex, COL_GREAT)

        # 1. HEADER BAR
        draw_round_rect(frame, 22, 12, W - 22, 70, PANEL_BG, radius=10, alpha=0.92)
        draw_round_rect(frame, 22, 12, W - 22, 70, PANEL_BORDER, radius=10, thickness=1)

        draw_round_rect(frame, 32, 20, 266, 62, sec_col, radius=8, alpha=0.94)
        put_text(frame, sec.name.upper()[:18], (149, 44), scale=0.58, color=contrast_ink(sec_col), thickness=2, align="center", shadow=False)
        put_text(frame, sec.subtitle[:26], (149, 58), scale=0.38, color=contrast_ink(sec_col), thickness=1, align="center", shadow=False)

        put_text(frame, song.title[:34], (286, 40), scale=0.68, color=INK_BRIGHT, thickness=2)
        meta_str = f"Key: {song.key_label or 'C'}  |  {song.bpm:.0f} BPM ({song.tempo_scale:.2f}x)  |  Range: {self.profile.label}"
        put_text(frame, meta_str, (286, 61), scale=0.44, color=INK_MUTED, thickness=1)

        draw_round_rect(frame, 1140, 18, W - 32, 64, PANEL_DARK, radius=8, alpha=0.95)
        put_text(frame, f"SCORE {total_score:,}", (1158, 40), scale=0.54, color=COL_GOLD, thickness=2)
        put_text(frame, f"COMBO {combo}x", (1158, 58), scale=0.42, color=COL_GREAT if combo >= 5 else INK_MUTED, thickness=1)
        acc_str = f"{summ['accuracy_pct']:.0f}% ({summ['grade']})"
        put_text(frame, acc_str, (W - 46, 48), scale=0.60, color=COL_PERFECT if summ["accuracy_pct"] >= 80 else INK_BRIGHT, thickness=2, align="right")

        # 2. PITCH HIGHWAY
        hx1, hy1, hx2, hy2 = HWY_BOX
        draw_round_rect(frame, hx1, hy1, hx2, hy2, PANEL_DARK, radius=12, alpha=0.94)
        draw_round_rect(frame, hx1, hy1, hx2, hy2, PANEL_BORDER, radius=12, thickness=1)

        center_m = self._compute_target_center(t)
        m_lo = int(math.floor(center_m - self.midi_span * 0.5)) - 1
        m_hi = int(math.ceil(center_m + self.midi_span * 0.5)) + 1

        for m in range(m_lo, m_hi + 1):
            yy = self._midi_to_y(float(m), center_m, hy1, hy2)
            if yy < hy1 + 18 or yy > hy2 - 14:
                continue
            pc = m % 12
            is_c = (pc == 0)
            is_white = pc in (0, 2, 4, 5, 7, 9, 11)
            line_col = (72, 60, 52) if is_c else ((48, 39, 34) if is_white else (34, 28, 25))
            cv2.line(frame, (hx1 + 62, yy), (hx2 - 10, yy), line_col, 1, cv2.LINE_AA)
            if is_c or pc in (4, 7, 9):
                put_text(frame, midi_to_name(m, song.prefer_flats), (hx1 + 56, yy + 4), scale=0.42, color=INK_BRIGHT if is_c else INK_DIM, align="right", shadow=False)

        t_left = t - self.window_past_s
        t_right = t + self.window_future_s
        now_x = self._time_to_x(t, t, hx1, hx2)

        b_start = max(0, bisect.bisect_left(song.bar_t0s, t_left) - 1)
        for b_idx in range(b_start, len(song.bars)):
            b = song.bars[b_idx]
            if b.t0 > t_right:
                break
            if b.t1 < t_left:
                continue

            bx0 = max(hx1 + 64, self._time_to_x(b.t0, t, hx1, hx2))
            bx1 = min(hx2 - 8, self._time_to_x(b.t1, t, hx1, hx2))

            if b.solo_mode == "improv_zone" and bx1 > bx0 + 4:
                draw_round_rect(frame, bx0, hy1 + 10, bx1, hy2 - 10, (55, 40, 68), radius=6, alpha=0.35)
                b_sec = song.sections[b.sec_idx]
                for cslot in b.chords:
                    cx0 = max(hx1 + 64, self._time_to_x(cslot.t0, t, hx1, hx2))
                    cx1 = min(hx2 - 8, self._time_to_x(cslot.t1, t, hx1, hx2))
                    if cx1 <= cx0 + 4:
                        continue
                    cdef = song.chords[cslot.chord_name]
                    roi = frame[hy1 + 10 : hy2 - 10, cx0:cx1]
                    overlay = roi.copy()
                    for m in range(m_lo, m_hi + 1):
                        pc = m % 12
                        yy = self._midi_to_y(float(m), center_m, hy1, hy2)
                        if yy < hy1 + 22 or yy > hy2 - 18:
                            continue
                        ry = yy - (hy1 + 10)
                        if pc == cdef.root_pc:
                            cv2.rectangle(overlay, (0, ry - 6), (cx1 - cx0, ry + 6), (48, 145, 195), -1)
                        elif pc in cdef.triad_pcs:
                            cv2.rectangle(overlay, (0, ry - 5), (cx1 - cx0, ry + 5), (145, 120, 48), -1)
                        elif pc in cdef.color_pcs:
                            cv2.rectangle(overlay, (0, ry - 4), (cx1 - cx0, ry + 4), (135, 72, 118), -1)
                        elif pc in b_sec.scale_pcs:
                            cv2.rectangle(overlay, (0, ry - 2), (cx1 - cx0, ry + 2), (72, 76, 62), -1)
                    cv2.addWeighted(overlay, 0.55, roi, 0.45, 0.0, dst=roi)
                    put_text(frame, cslot.chord_name, (cx0 + 8, hy1 + 32), scale=0.46, color=COL_GOLD, thickness=1)

            if bx0 > hx1 + 64:
                is_loop = (loop_bar_idx == b.bar_idx)
                b_col = COL_GOLD if is_loop else (90, 76, 68)
                cv2.line(frame, (bx0, hy1 + 8), (bx0, hy2 - 8), b_col, 2 if is_loop else 1)
                put_text(frame, f"{b.bar_num}", (bx0 + 5, hy1 + 20), scale=0.38, color=COL_GOLD if is_loop else INK_DIM, shadow=False)

            for bt in range(1, song.beats_per_bar):
                bt_t = b.t0 + bt * song.spb
                if t_left <= bt_t <= t_right:
                    btx = self._time_to_x(bt_t, t, hx1, hx2)
                    if hx1 + 64 < btx < hx2 - 8:
                        cv2.line(frame, (btx, hy1 + 14), (btx, hy2 - 14), (44, 35, 31), 1)

        # Target Vocal Note Pills
        n_start = max(0, bisect.bisect_left(song.note_t0s, t_left) - 1)
        for idx in range(n_start, len(song.notes)):
            vn = song.notes[idx]
            if vn.t0 > t_right:
                break
            if vn.t1 < t_left:
                continue

            nx0 = max(hx1 + 64, self._time_to_x(vn.t0, t, hx1, hx2))
            nx1 = min(hx2 - 8, self._time_to_x(vn.t1, t, hx1, hx2))
            if nx1 <= nx0 + 2:
                continue

            ny = self._midi_to_y(vn.midi, center_m, hy1, hy2)
            ny_end = self._midi_to_y(vn.slide_to_midi if vn.slide_to_midi is not None else vn.midi, center_m, hy1, hy2)
            is_cur = (vn.t0 - 0.03) <= t <= (vn.t1 + 0.04)
            is_past = vn.t1 < t

            vn_sec_col = hex_to_bgr(song.sections[vn.sec_idx].color_hex, sec_col)
            base_col = COL_SOLO if vn.is_solo_riff else vn_sec_col
            if is_cur:
                pill_col = blend_bgr(base_col, (255, 255, 255), 0.25)
            elif is_past:
                pill_col = blend_bgr(base_col, PANEL_DARK, 0.58)
            else:
                pill_col = blend_bgr(base_col, PANEL_DARK, 0.20)

            if vn.slide_to_midi is not None:
                pts = np.array([
                    [nx0, ny - 10], [nx1, ny_end - 10],
                    [nx1, ny_end + 10], [nx0, ny + 10],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [pts], pill_col, cv2.LINE_AA)
                cv2.polylines(frame, [pts], True, INK_BRIGHT if is_cur else base_col, 2 if is_cur else 1, cv2.LINE_AA)
            else:
                draw_round_rect(frame, nx0, ny - 12, nx1, ny + 12, pill_col, radius=8)
                if is_cur:
                    draw_round_rect(frame, nx0 - 1, ny - 13, nx1 + 1, ny + 13, INK_BRIGHT, radius=9, thickness=2)

            if vn.art == "vibrato" and (nx1 - nx0) > 28:
                wv_pts = []
                for wx in range(nx0 + 6, nx1 - 4, 4):
                    wy = ny + int(round(3.5 * math.sin((wx - nx0) * 0.25)))
                    wv_pts.append([wx, wy])
                if len(wv_pts) >= 2:
                    cv2.polylines(frame, [np.array(wv_pts, dtype=np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)

            pill_w = nx1 - nx0
            ink_p = contrast_ink(pill_col)
            if pill_w >= 40 and vn.syllable:
                lbl = vn.syllable[: max(3, pill_w // 10)]
                put_text(frame, lbl, (nx0 + 8, ny + 5), scale=0.45, color=ink_p, thickness=1, shadow=False)
            if pill_w >= 26 and nx0 + 34 < hx2:
                put_text(frame, vn.label, (nx0 + 4, max(hy1 + 26, ny - 16)), scale=0.38, color=INK_BRIGHT if is_cur else INK_MUTED, shadow=True)

        # Playhead Line
        cv2.line(frame, (now_x, hy1 + 6), (now_x, hy2 - 6), (255, 248, 225), 2, cv2.LINE_AA)
        cv2.circle(frame, (now_x, hy1 + 10), 4, COL_GOLD, -1, cv2.LINE_AA)

        # Live Sung Pitch Trail
        prev_pt: Optional[Tuple[int, int]] = None
        prev_tp_t: float = -1e9
        for tp in trail_pts:
            if tp.t < t_left or tp.t > t + 0.05 or tp.tier == "unvoiced" or tp.sung_midi <= 1.0:
                prev_pt = None
                continue
            if tp.t < prev_tp_t or (tp.t - prev_tp_t) > 0.14:
                prev_pt = None
            tx = self._time_to_x(tp.t, t, hx1, hx2)
            ty = int(clamp(self._midi_to_y(tp.sung_midi, center_m, hy1, hy2), hy1 + 14, hy2 - 14))
            col = tier_color(tp.tier)
            if prev_pt is not None and abs(tx - prev_pt[0]) < 45 and abs(ty - prev_pt[1]) < 95:
                cv2.line(frame, prev_pt, (tx, ty), col, 4, cv2.LINE_AA)
            prev_pt = (tx, ty)
            prev_tp_t = tp.t

        # Live Singer Cursor Orb
        eff_m = float(last_eval.get("effective_midi", 0.0))
        raw_m = float(last_eval.get("raw_midi", 0.0))
        tier = str(last_eval.get("tier", "unvoiced"))
        oct_sh = int(last_eval.get("octave_shift", 0))
        if tier != "unvoiced" and eff_m > 1.0:
            cy = int(clamp(self._midi_to_y(eff_m, center_m, hy1, hy2), hy1 + 16, hy2 - 16))
            orb_col = tier_color(tier)
            cv2.circle(frame, (now_x, cy), 13, orb_col, 2, cv2.LINE_AA)
            cv2.circle(frame, (now_x, cy), 7, (255, 255, 255), -1, cv2.LINE_AA)
            badge = f"{midi_to_name(raw_m or eff_m, song.prefer_flats)}" + (" (OCT)" if oct_sh != 0 else "")
            put_text(frame, badge, (now_x + 16, cy + 4), scale=0.45, color=orb_col, thickness=2)

        # Floating Popups
        for pop in popups:
            age = t - pop.t_created
            if 0.0 <= age <= 1.1:
                py = int(clamp(self._midi_to_y(pop.midi, center_m, hy1, hy2) - int(age * 36), hy1 + 26, hy2 - 18))
                put_text(frame, pop.text, (now_x + 28, py), scale=0.58, color=tier_color(pop.tier), thickness=2)

        # Top-Right Mode & Register Badges
        reg_lbl = classify_register(raw_m or eff_m, self.profile) if tier != "unvoiced" else ""
        mode_tags = [
            "OCTAVE-FREE" if self.octave_free else "EXACT OCT",
            "SPEAKER-SAFE" if self.speaker_safe else "HEADPHONES",
        ]
        if reg_lbl:
            mode_tags.append(reg_lbl)
        tag_x = hx2 - 14
        for tag in reversed(mode_tags):
            (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
            bx = tag_x - tw - 18
            tcol = COL_GOLD if tag in ("CHEST", "MIX", "HEAD") else ((72, 118, 76) if tag == "SPEAKER-SAFE" else (115, 78, 52))
            draw_round_rect(frame, bx, hy1 + 10, tag_x, hy1 + 32, tcol, radius=6, alpha=0.88)
            put_text(frame, tag, (bx + 9, hy1 + 25), scale=0.40, color=INK_BRIGHT, thickness=1, shadow=False)
            tag_x = bx - 8

        # Count-in Overlay
        if t < song.ci_end_s:
            rem_b = int(math.ceil((song.ci_end_s - t) / max(0.05, song.spb)))
            draw_round_rect(frame, (hx1 + hx2) // 2 - 120, (hy1 + hy2) // 2 - 58, (hx1 + hx2) // 2 + 120, (hy1 + hy2) // 2 + 58, PANEL_BG, radius=14, alpha=0.92)
            draw_round_rect(frame, (hx1 + hx2) // 2 - 120, (hy1 + hy2) // 2 - 58, (hx1 + hx2) // 2 + 120, (hy1 + hy2) // 2 + 58, COL_GOLD, radius=14, thickness=2)
            put_text(frame, f"COUNT-IN: {max(1, rem_b)}", ((hx1 + hx2) // 2, (hy1 + hy2) // 2 + 6), scale=0.95, color=COL_GOLD, thickness=2, align="center")
            put_text(frame, "Take a calm breath...", ((hx1 + hx2) // 2, (hy1 + hy2) // 2 + 38), scale=0.48, color=INK_MUTED, align="center")

        if paused:
            draw_round_rect(frame, (hx1 + hx2) // 2 - 90, hy1 + 48, (hx1 + hx2) // 2 + 90, hy1 + 88, (40, 40, 180), radius=8, alpha=0.92)
            put_text(frame, "PAUSED", ((hx1 + hx2) // 2, hy1 + 75), scale=0.68, color=INK_BRIGHT, thickness=2, align="center")

        # 3. SIDE PRECISION TUNER & MONITOR
        sx1, sy1, sx2, sy2 = SIDE_BOX
        scx = (sx1 + sx2) // 2
        draw_round_rect(frame, sx1, sy1, sx2, sy2, PANEL_BG, radius=12, alpha=0.94)
        draw_round_rect(frame, sx1, sy1, sx2, sy2, PANEL_BORDER, radius=12, thickness=1)

        put_text(frame, "PRECISION PITCH TUNER", (scx, sy1 + 26), scale=0.48, color=INK_MUTED, thickness=1, align="center")

        tgt_m = last_eval.get("target_midi")
        cents_err = float(last_eval.get("cents_err", 0.0))
        if tier != "unvoiced" and (raw_m > 1.0 or eff_m > 1.0):
            disp_m = raw_m if raw_m > 1.0 else eff_m
            note_txt = midi_to_name(disp_m, song.prefer_flats)
            hz_txt = f"{midi_to_freq(disp_m):.1f} Hz"
            n_col = tier_color(tier)
        else:
            note_txt = "--"
            hz_txt = "Sing into mic"
            n_col = INK_DIM

        put_text(frame, note_txt, (scx, sy1 + 82), scale=1.55, color=n_col, thickness=3, align="center")
        put_text(frame, hz_txt, (scx, sy1 + 106), scale=0.44, color=INK_MUTED, align="center")

        if tgt_m is not None:
            oct_tag = f" ({-oct_sh:+d} oct)" if (tier != "unvoiced" and oct_sh != 0) else ""
            tgt_txt = f"Target: {midi_to_name(tgt_m, song.prefer_flats)}{oct_tag}"
        else:
            tgt_txt = "Target: Freestyle / Rest"
        put_text(frame, tgt_txt, (scx, sy1 + 128), scale=0.44, color=COL_GOLD if tgt_m is not None else INK_DIM, align="center")

        arc_cx, arc_cy, arc_r = scx, sy1 + 236, 86
        cv2.ellipse(frame, (arc_cx, arc_cy), (arc_r, arc_r), 0, 200, 340, (68, 56, 50), 8, cv2.LINE_AA)
        cv2.ellipse(frame, (arc_cx, arc_cy), (arc_r, arc_r), 0, 255, 285, COL_PERFECT, 8, cv2.LINE_AA)
        put_text(frame, "-50c", (arc_cx - arc_r - 6, arc_cy - 10), scale=0.38, color=INK_DIM, align="right", shadow=False)
        put_text(frame, "0c", (arc_cx, arc_cy - arc_r - 10), scale=0.38, color=COL_PERFECT, align="center", shadow=False)
        put_text(frame, "+50c", (arc_cx + arc_r + 6, arc_cy - 10), scale=0.38, color=INK_DIM, align="left", shadow=False)

        if tier != "unvoiced":
            c_clamped = clamp(cents_err, -50.0, 50.0)
            ang = math.radians(270.0 + (c_clamped / 50.0) * 70.0)
            nx = int(round(arc_cx + (arc_r - 12) * math.cos(ang)))
            ny_a = int(round(arc_cy + (arc_r - 12) * math.sin(ang)))
            cv2.line(frame, (arc_cx, arc_cy), (nx, ny_a), n_col, 3, cv2.LINE_AA)
            cv2.circle(frame, (arc_cx, arc_cy), 6, n_col, -1, cv2.LINE_AA)
            c_dir = "ON PITCH" if abs(cents_err) <= 15 else ("SHARP" if cents_err > 0 else "FLAT")
            put_text(frame, f"{cents_err:+.0f}c  ({c_dir})", (scx, arc_cy + 24), scale=0.46, color=n_col, thickness=1, align="center")
        else:
            cv2.line(frame, (arc_cx, arc_cy), (arc_cx, arc_cy - arc_r + 14), INK_DIM, 2, cv2.LINE_AA)
            cv2.circle(frame, (arc_cx, arc_cy), 5, INK_DIM, -1, cv2.LINE_AA)
            put_text(frame, "Waiting for voice...", (scx, arc_cy + 24), scale=0.43, color=INK_DIM, align="center")

        my_bar = sy1 + 292
        put_text(frame, "MIC INPUT & BLEED GUARD", (sx1 + 18, my_bar), scale=0.40, color=INK_MUTED)
        draw_round_rect(frame, sx1 + 18, my_bar + 10, sx2 - 18, my_bar + 28, PANEL_DARK, radius=5)
        rms_fill = clamp(mic_rms / 0.14, 0.0, 1.0)
        fw = int(round((sx2 - sx1 - 36) * rms_fill))
        m_col = COL_CLOSE if bleed_blocked else (COL_PERFECT if tier != "unvoiced" else (85, 80, 75))
        if fw > 4:
            draw_round_rect(frame, sx1 + 18, my_bar + 10, sx1 + 18 + fw, my_bar + 28, m_col, radius=5)
        b_status = "BLEED GUARDED (SPEAKER)" if bleed_blocked else ("VOICE LOCKED" if tier != "unvoiced" else "SILENT / LISTENING")
        put_text(frame, b_status, (sx1 + 18, my_bar + 46), scale=0.40, color=COL_CLOSE if bleed_blocked else (COL_PERFECT if tier != "unvoiced" else INK_DIM))

        vy_box = sy1 + 356
        draw_round_rect(frame, sx1 + 16, vy_box, sx2 - 16, vy_box + 54, PANEL_DARK, radius=8)
        put_text(frame, "VIBRATO METER", (sx1 + 28, vy_box + 20), scale=0.40, color=INK_MUTED)
        if vib_hz > 0.0:
            put_text(frame, f"{vib_hz:.1f} Hz  |  +/-{vib_cents:.0f}c", (sx1 + 28, vy_box + 42), scale=0.46, color=COL_VIOLET, thickness=1)
        else:
            put_text(frame, "Hold long note with gentle pulse", (sx1 + 28, vy_box + 42), scale=0.38, color=INK_DIM)

        ry_box = sy1 + 424
        put_text(frame, "BACKING SPECTRUM (LIVE)", (sx1 + 18, ry_box + 12), scale=0.38, color=INK_DIM)
        if spec_row is not None and len(spec_row) == 16:
            self._rta_smooth = 0.65 * self._rta_smooth + 0.35 * spec_row
        else:
            self._rta_smooth *= 0.85
        bar_w = (sx2 - sx1 - 36) / 16.0
        for b_i in range(16):
            bx0 = int(round(sx1 + 18 + b_i * bar_w + 2))
            bx1 = int(round(sx1 + 18 + (b_i + 1) * bar_w - 2))
            bh = int(round(clamp(float(self._rta_smooth[b_i]), 0.05, 1.0) * 66))
            cv2.rectangle(frame, (bx0, sy2 - 16 - bh), (bx1, sy2 - 16), blend_bgr(sec_col, COL_GOLD, b_i / 15.0), -1)

        # 4. LYRICS & COACHING STAGE
        lx1, ly1, lx2, ly2 = LYRIC_BOX
        draw_round_rect(frame, lx1, ly1, lx2, ly2, PANEL_BG, radius=12, alpha=0.95)
        draw_round_rect(frame, lx1, ly1, lx2, ly2, PANEL_BORDER, radius=12, thickness=1)

        cname = slot.chord_name if slot is not None else "-"
        draw_round_rect(frame, lx1 + 16, ly1 + 16, lx1 + 224, ly1 + 106, PANEL_DARK, radius=10)
        put_text(frame, "CHORD", (lx1 + 120, ly1 + 36), scale=0.40, color=INK_DIM, align="center")
        put_text(frame, cname, (lx1 + 120, ly1 + 78), scale=1.05, color=COL_GOLD, thickness=2, align="center")
        if bar is not None:
            beat_in_bar = int(clamp((t - bar.t0) / max(0.05, song.spb), 0, song.beats_per_bar - 1)) + 1
            put_text(frame, f"Bar {bar.bar_num}/{len(song.bars)}  Beat {beat_in_bar}/{song.beats_per_bar}", (lx1 + 120, ly1 + 98), scale=0.38, color=INK_MUTED, align="center")

        cur_x_start = lx1 + 250
        if bar is not None and bar.solo_mode == "improv_zone":
            improv_role = str(last_eval.get("improv_role", ""))
            put_text(frame, "VOCAL SOLO - FREESTYLE IMPROVISATION ZONE", (cur_x_start, ly1 + 44), scale=0.68, color=COL_VIOLET, thickness=2)
            scale_notes = " - ".join(pc_name(pc, sec.prefer_flats) for pc in sec.scale_pcs)
            put_text(frame, f"Scale ({sec.scale_name}): {scale_notes}    |    Gold=Root   Cyan=3rd/5th   Violet=Color", (cur_x_start, ly1 + 78), scale=0.48, color=INK_BRIGHT)
            if improv_role:
                put_text(frame, f"You hit: {improv_role}", (cur_x_start, ly1 + 110), scale=0.52, color=tier_color(tier), thickness=2)
        elif bar is not None:
            syl_notes = [n for n in bar.notes if n.syllable.strip()]
            if syl_notes:
                if bar.lyric_line:
                    put_text(frame, bar.lyric_line, (cur_x_start, ly1 + 34), scale=0.46, color=INK_MUTED)
                avail_w = max(200, (lx2 - 36) - cur_x_start)
                est_w = 0
                for n in syl_notes:
                    txt_m = n.syllable + (" " if n.word_end else "-")
                    (tw_m, _), _ = cv2.getTextSize(sanitize_ascii(txt_m), cv2.FONT_HERSHEY_DUPLEX, 0.84, 2)
                    est_w += tw_m + (2 if n.word_end else 0)
                fit_scale = clamp(avail_w / max(1, est_w), 0.54, 1.0)
                sx_cur = cur_x_start
                sy_base = ly1 + 82
                for n in syl_notes:
                    txt = n.syllable + (" " if n.word_end else "-")
                    is_active = (n.t0 - 0.04) <= t <= (n.t1 + 0.05)
                    is_done = t > n.t1 + 0.05
                    sc_txt = (0.92 if is_active else 0.78) * fit_scale
                    col_txt = COL_GOLD if is_active else (INK_DIM if is_done else INK_BRIGHT)
                    tw, _ = put_text(frame, txt, (sx_cur, sy_base), scale=sc_txt, color=col_txt, thickness=2 if is_active else 1)
                    if is_active:
                        cv2.line(frame, (sx_cur, sy_base + 8), (sx_cur + max(8, tw - 4), sy_base + 8), COL_GOLD, 3, cv2.LINE_AA)
                    sx_cur += tw + (2 if n.word_end else 0)
                    if sx_cur > lx2 - 24:
                        break
            else:
                line_disp = bar.lyric_line or ("Count-In..." if t < song.ci_end_s else "Listen to the groove...")
                put_text(frame, line_disp, (cur_x_start, ly1 + 76), scale=0.82, color=INK_BRIGHT, thickness=2)

            if bar.lyric_next:
                put_text(frame, f"NEXT: {bar.lyric_next}", (cur_x_start, ly1 + 124), scale=0.50, color=INK_MUTED)
        else:
            put_text(frame, f"Get ready for: {song.bars[0].lyric_line if song.bars else song.title}", (cur_x_start, ly1 + 76), scale=0.76, color=COL_GOLD, thickness=2)

        draw_round_rect(frame, lx1 + 16, ly2 - 42, lx2 - 16, ly2 - 10, PANEL_DARK, radius=6)
        tip_txt = sec.tip or "Support from your diaphragm, keep your jaw relaxed, and listen to the chord chimes."
        put_text(frame, f"VOCAL COACH: {tip_txt}", (lx1 + 28, ly2 - 20), scale=0.44, color=COL_GREAT)

        toast_msg, toast_until = self._status_toast
        if toast_msg and time.time() < toast_until:
            draw_round_rect(frame, W // 2 - 240, ly1 - 44, W // 2 + 240, ly1 - 8, (48, 38, 32), radius=8, alpha=0.94)
            draw_round_rect(frame, W // 2 - 240, ly1 - 44, W // 2 + 240, ly1 - 8, COL_GOLD, radius=8, thickness=1)
            put_text(frame, toast_msg, (W // 2, ly1 - 20), scale=0.48, color=COL_GOLD, thickness=1, align="center")

        # 5. PROGRESS TIMELINE & HOTKEYS
        px1, py1, px2, py2 = PROG_BAR
        draw_round_rect(frame, px1, py1, px2, py2, PANEL_DARK, radius=6)
        prog_u = clamp(t / max(0.1, song.total_dur_s), 0.0, 1.0)
        fill_x = int(round(px1 + (px2 - px1) * prog_u))
        if fill_x > px1 + 6:
            draw_round_rect(frame, px1, py1, fill_x, py2, sec_col, radius=6)
        for s_item in song.sections:
            mx = int(round(px1 + (px2 - px1) * clamp(s_item.t0 / max(0.1, song.total_dur_s), 0.0, 1.0)))
            cv2.line(frame, (mx, py1 - 2), (mx, py2 + 2), INK_BRIGHT, 1)
        if loop_bar_idx is not None and 0 <= loop_bar_idx < len(song.bars):
            lb = song.bars[loop_bar_idx]
            lx_0 = int(round(px1 + (px2 - px1) * clamp(lb.t0 / max(0.1, song.total_dur_s), 0.0, 1.0)))
            lx_1 = int(round(px1 + (px2 - px1) * clamp(lb.t1 / max(0.1, song.total_dur_s), 0.0, 1.0)))
            cv2.rectangle(frame, (lx_0, py1 - 3), (max(lx_0 + 4, lx_1), py2 + 3), COL_GOLD, 2)

        put_text(frame, f"{t:05.1f}s / {song.total_dur_s:05.1f}s", (px1, py2 + 24), scale=0.44, color=INK_MUTED)
        hotkeys = "SPACE:Pause  R:Hear Phrase  L:Loop Bar  H:Headphones  O:Octave-Free  +/-:Key  F:Fit Voice  V:Range  T:Tempo  C:Calibrate  ESC:Lobby"
        put_text(frame, hotkeys, (px2, py2 + 24), scale=0.41, color=INK_DIM, align="right")
        if backend_name:
            put_text(frame, f"Audio: {backend_name}", (px1 + 145, py2 + 24), scale=0.40, color=INK_DIM)

        return frame


# ==============================================================================
# LOBBY, CALIBRATION & SCORECARD RENDERERS
# ==============================================================================

def render_lobby_frame(
    catalog: List[Dict[str, Any]],
    selected_idx: int,
    range_key: str,
    speaker_safe: bool,
    octave_free: bool,
    tempo_scale: float,
    auto_fit: bool,
    demo_mode: bool,
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
    img = make_studio_gradient(W, H)
    hitboxes: Dict[str, Tuple[int, int, int, int]] = {}
    profile = VOCAL_RANGES[range_key]

    put_text(img, "VOCAL STUDIO COACH", (48, 58), scale=1.15, color=INK_BRIGHT, thickness=2)
    put_text(img, "Real-Time Singing, Pitch Highway & Vocal Solo Trainer (Live Streaming Synth)", (48, 86), scale=0.50, color=INK_MUTED)

    lx1, ly1, lx2, ly2 = 46, 114, 960, 816
    draw_round_rect(img, lx1, ly1, lx2, ly2, PANEL_BG, radius=14, alpha=0.95)
    draw_round_rect(img, lx1, ly1, lx2, ly2, PANEL_BORDER, radius=14, thickness=1)
    put_text(img, "SELECT A SONG OR VOCAL WARMUP", (lx1 + 24, ly1 + 36), scale=0.58, color=COL_GOLD, thickness=2)

    visible_n = 7
    win_start = max(0, min(max(0, len(catalog) - visible_n), selected_idx - 3))
    y_cur = ly1 + 56
    for idx in range(win_start, min(len(catalog), win_start + visible_n)):
        item = catalog[idx]
        cy1, cy2 = y_cur, y_cur + 88
        is_sel = (idx == selected_idx)
        card_col = (64, 52, 46) if is_sel else PANEL_DARK
        draw_round_rect(img, lx1 + 20, cy1, lx2 - 20, cy2, card_col, radius=10)
        if is_sel:
            draw_round_rect(img, lx1 + 20, cy1, lx2 - 20, cy2, COL_GOLD, radius=10, thickness=2)
        hitboxes[f"song_{idx}"] = (lx1 + 20, cy1, lx2 - 20, cy2)

        put_text(img, item["title"][:44], (lx1 + 38, cy1 + 34), scale=0.66, color=COL_GOLD if is_sel else INK_BRIGHT, thickness=2)
        sub = f"{item['genre']}  |  {item['bpm']:.0f} BPM  |  Key: {item['key'] or 'C'}  |  Range: {item['range_str']}  |  {item['duration_s']:.0f}s"
        put_text(img, sub, (lx1 + 38, cy1 + 64), scale=0.44, color=INK_MUTED)
        if item["has_vocal_solo"]:
            draw_round_rect(img, lx2 - 178, cy1 + 24, lx2 - 36, cy1 + 54, (130, 82, 52), radius=6)
            put_text(img, "VOCAL SOLO", (lx2 - 107, cy1 + 44), scale=0.42, color=INK_BRIGHT, align="center", shadow=False)
        y_cur += 98

    rx1, ry1, rx2, ry2 = 986, 114, W - 46, 816
    draw_round_rect(img, rx1, ry1, rx2, ry2, PANEL_BG, radius=14, alpha=0.95)
    draw_round_rect(img, rx1, ry1, rx2, ry2, PANEL_BORDER, radius=14, thickness=1)
    put_text(img, "VOCAL RIG & SETTINGS", (rx1 + 24, ry1 + 36), scale=0.58, color=COL_GOLD, thickness=2)

    sel_item = catalog[selected_idx] if catalog else None
    if sel_item:
        put_text(img, sel_item["title"][:34], (rx1 + 24, ry1 + 74), scale=0.62, color=INK_BRIGHT, thickness=2)
        desc = sel_item.get("description", "")[:110]
        put_text(img, desc[:55], (rx1 + 24, ry1 + 102), scale=0.42, color=INK_MUTED)
        if len(desc) > 55:
            put_text(img, desc[55:110], (rx1 + 24, ry1 + 124), scale=0.42, color=INK_MUTED)

    rows = [
        ("range", f"[V] Vocal Range: {profile.label}", COL_GREAT),
        ("audio", f"[H] Audio Mode: {'Speaker-Safe (No Bleed)' if speaker_safe else 'Headphones (Full Band)'}", COL_PERFECT if speaker_safe else COL_SOLO),
        ("oct", f"[O] Pitch Mode: {'Octave-Free (Any Voice)' if octave_free else 'Exact Octave'}", INK_BRIGHT),
        ("fit", f"[F] Auto-Fit Key: {'ON (Center to Range)' if auto_fit else 'OFF (Original Key)'}", COL_GOLD if auto_fit else INK_MUTED),
        ("tempo", f"[T] Practice Tempo: {tempo_scale:.2f}x", INK_BRIGHT),
        ("demo", f"[D] Input Driver: {'Demo Singer' if demo_mode else 'Live Microphone'}", COL_CLOSE if demo_mode else COL_PERFECT),
    ]
    sy = ry1 + 154
    for key_id, label, col in rows:
        draw_round_rect(img, rx1 + 24, sy, rx2 - 24, sy + 52, PANEL_DARK, radius=8)
        put_text(img, label, (rx1 + 40, sy + 33), scale=0.48, color=col, thickness=1)
        hitboxes[f"toggle_{key_id}"] = (rx1 + 24, sy, rx2 - 24, sy + 52)
        sy += 62

    draw_round_rect(img, rx1 + 24, ry2 - 150, rx2 - 24, ry2 - 90, (55, 118, 62), radius=10)
    put_text(img, "[ENTER]  START SINGING", ((rx1 + rx2) // 2, ry2 - 112), scale=0.72, color=INK_BRIGHT, thickness=2, align="center")
    hitboxes["btn_start"] = (rx1 + 24, ry2 - 150, rx2 - 24, ry2 - 90)

    draw_round_rect(img, rx1 + 24, ry2 - 76, rx2 - 24, ry2 - 22, (112, 82, 46), radius=10)
    put_text(img, "[C]  MIC & BLEED CALIBRATION WIZARD", ((rx1 + rx2) // 2, ry2 - 42), scale=0.52, color=INK_BRIGHT, thickness=1, align="center")
    hitboxes["btn_cal"] = (rx1 + 24, ry2 - 76, rx2 - 24, ry2 - 22)

    put_text(img, "UP/DOWN: Select Song   |   ENTER: Start   |   C: Calibrate Mic   |   V/H/O/F/T/D: Toggle Settings   |   ESC: Quit", (W // 2, H - 28), scale=0.46, color=INK_DIM, align="center")
    return img, hitboxes


def render_calibration_frame(step: int, msg: str, sub: str, done_info: str = "") -> np.ndarray:
    img = make_studio_gradient(W, H)
    draw_round_rect(img, 240, 150, W - 240, H - 150, PANEL_BG, radius=18, alpha=0.96)
    draw_round_rect(img, 240, 150, W - 240, H - 150, COL_GOLD, radius=18, thickness=2)

    put_text(img, "3-STEP MIC & SPEAKER-BLEED CALIBRATION", (W // 2, 224), scale=0.88, color=COL_GOLD, thickness=2, align="center")
    steps = ["1. Quiet Room Floor", "2. Speaker Bleed Gate", "3. Your Voice Center"]
    sx = 310
    for i, st in enumerate(steps, 1):
        col = COL_PERFECT if i < step else (COL_GOLD if i == step else INK_DIM)
        draw_round_rect(img, sx, 266, sx + 300, 314, PANEL_DARK, radius=8)
        if i == step:
            draw_round_rect(img, sx, 266, sx + 300, 314, COL_GOLD, radius=8, thickness=2)
        put_text(img, st, (sx + 150, 297), scale=0.48, color=col, thickness=1, align="center")
        sx += 340

    put_text(img, msg, (W // 2, 410), scale=0.78, color=INK_BRIGHT, thickness=2, align="center")
    put_text(img, sub, (W // 2, 460), scale=0.52, color=INK_MUTED, align="center")
    if done_info:
        put_text(img, done_info, (W // 2, 540), scale=0.54, color=COL_PERFECT, thickness=1, align="center")
    put_text(img, "Press SPACE / ENTER to run current step   |   ESC to skip back", (W // 2, H - 200), scale=0.48, color=INK_DIM, align="center")
    return img


def render_scorecard_frame(
    song: VocalSong,
    summ: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
    img = make_studio_gradient(W, H)
    hitboxes: Dict[str, Tuple[int, int, int, int]] = {}

    draw_round_rect(img, 180, 76, W - 180, H - 76, PANEL_BG, radius=18, alpha=0.96)
    draw_round_rect(img, 180, 76, W - 180, H - 76, COL_GOLD, radius=18, thickness=2)

    put_text(img, "PERFORMANCE SCORECARD", (W // 2, 138), scale=0.95, color=COL_GOLD, thickness=2, align="center")
    put_text(img, f"{song.title}  ({song.key_label or 'C'} @ {song.bpm:.0f} BPM)", (W // 2, 174), scale=0.54, color=INK_MUTED, align="center")

    grade = str(summ["grade"])
    g_col = COL_PERFECT if grade in ("S+", "S", "A") else (COL_CLOSE if grade in ("B", "C") else INK_MUTED)
    cv2.circle(img, (380, 320), 92, g_col, 4, cv2.LINE_AA)
    put_text(img, grade, (380, 344), scale=2.2, color=g_col, thickness=4, align="center")
    put_text(img, "GRADE", (380, 444), scale=0.46, color=INK_DIM, align="center")

    metrics = [
        ("TOTAL SCORE", f"{summ['score']:,}", COL_GOLD),
        ("PITCH ACCURACY", f"{summ['accuracy_pct']:.1f}%", COL_PERFECT),
        ("MEAN PITCH ERROR", f"{summ['mean_abs_cents']:.1f} cents", COL_GREAT),
        ("PITCH STABILITY", f"{summ['stability_pct']:.1f}%", INK_BRIGHT),
        ("BEST STREAK", f"{summ['best_combo']}x", COL_CLOSE),
        ("VIBRATO FRAMES", f"{summ['vibrato_hits']}", COL_VIOLET),
    ]
    mx, my = 560, 232
    for i, (lbl, val, col) in enumerate(metrics):
        bx = mx + (i % 2) * 390
        by = my + (i // 2) * 86
        draw_round_rect(img, bx, by, bx + 360, by + 72, PANEL_DARK, radius=10)
        put_text(img, lbl, (bx + 18, by + 26), scale=0.40, color=INK_DIM)
        put_text(img, val, (bx + 18, by + 56), scale=0.68, color=col, thickness=2)

    put_text(img, "SECTION BREAKDOWN", (240, 520), scale=0.50, color=INK_MUTED, thickness=1)
    secs_show = summ.get("sections", [])[:5]
    n_sc = max(1, len(secs_show))
    card_gap = 18
    avail_sec_w = (W - 240) - 240
    card_w = min(265, (avail_sec_w - card_gap * (n_sc - 1)) // n_sc)
    sx = 240
    for s_item in secs_show:
        draw_round_rect(img, sx, 538, sx + card_w, 636, PANEL_DARK, radius=10)
        put_text(img, s_item["name"][: max(12, card_w // 14)], (sx + 14, 568), scale=0.45, color=INK_BRIGHT, thickness=1)
        acc_s = s_item["accuracy_pct"]
        put_text(img, f"{acc_s:.1f}%", (sx + 14, 610), scale=0.72, color=COL_PERFECT if acc_s >= 78 else COL_CLOSE, thickness=2)
        sx += card_w + card_gap

    draw_round_rect(img, 380, H - 168, 760, H - 104, (55, 118, 62), radius=10)
    put_text(img, "[R / ENTER]  SING AGAIN", (570, H - 128), scale=0.62, color=INK_BRIGHT, thickness=2, align="center")
    hitboxes["retry"] = (380, H - 168, 760, H - 104)

    draw_round_rect(img, 840, H - 168, 1220, H - 104, (92, 72, 58), radius=10)
    put_text(img, "[ESC]  SONG LOBBY", (1030, H - 128), scale=0.62, color=INK_BRIGHT, thickness=2, align="center")
    hitboxes["lobby"] = (840, H - 168, 1220, H - 104)

    return img, hitboxes


# ==============================================================================
# INTERACTIVE APPLICATION CONTROLLER
# ==============================================================================

class SingingTrainerApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.songs_dir = os.path.abspath(args.songs_dir)
        self.catalog = discover_song_catalog(self.songs_dir)
        self.selected_idx = 0
        if args.song:
            target_abs = os.path.abspath(args.song)
            matched = [i for i, c in enumerate(self.catalog) if os.path.abspath(c["path"]) == target_abs]
            if matched:
                self.selected_idx = matched[0]
            elif os.path.exists(target_abs):
                s = VocalSongCompiler.compile(target_abs)
                self.catalog.insert(0, {
                    "path": target_abs,
                    "filename": os.path.basename(target_abs),
                    "title": s.title,
                    "artist": s.artist,
                    "genre": s.genre,
                    "difficulty": s.difficulty,
                    "bpm": s.bpm,
                    "key": s.key_label,
                    "prefer_flats": s.prefer_flats,
                    "duration_s": s.total_dur_s,
                    "n_notes": len(s.notes),
                    "has_vocal_solo": s.has_vocal_solo,
                    "vocal_min_midi": s.vocal_min_midi,
                    "vocal_max_midi": s.vocal_max_midi,
                    "range_str": f"{midi_to_name(s.vocal_min_midi)}-{midi_to_name(s.vocal_max_midi)}",
                    "description": s.description,
                })
                self.selected_idx = 0

        self.range_key = args.range if args.range in VOCAL_RANGES else "auto"
        self.speaker_safe = not args.headphones
        self.octave_free = not args.exact_octave
        self.tempo_scale = float(clamp(args.tempo, 0.65, 1.25))
        self.auto_fit = bool(args.auto_fit)
        self.demo_mode = bool(args.demo)
        self.demo_skill = float(args.demo_skill)
        self.backing_gain = float(args.backing_gain)

        self.cal_noise_floor_rms: float = 0.0032
        self.cal_bleed_ratio: float = 0.85

        self._hitboxes: Dict[str, Tuple[int, int, int, int]] = {}
        self._pending_click: Optional[Tuple[int, int]] = None
        self._pending_dblclick: Optional[Tuple[int, int]] = None
        self._window_closed: bool = False
        self._window_shown: bool = False

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            self._pending_dblclick = (x, y)

    def _show(self, img: np.ndarray) -> None:
        cv2.imshow(WIN_NAME, img)

    def _poll(self, delay_ms: int = 16) -> Optional[str]:
        res = _poll_key(delay_ms)
        self._window_shown = True
        return res

    def _window_alive(self) -> bool:
        if self._window_closed:
            return False
        if not self._window_shown:
            return True
        try:
            if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                self._window_closed = True
                return False
        except Exception:
            pass
        return True

    def _hit(self, x: int, y: int) -> Optional[str]:
        for name, (x1, y1, x2, y2) in self._hitboxes.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return name
        return None

    def _build_session_objects(
        self,
        song_path: str,
        transpose_st: int,
        tempo_scale: float,
    ) -> Tuple[VocalSong, SpeakerSafeBackingRenderer, RealtimeBackingEngine, YinPitchTracker, VocalPerformanceTracker]:
        prof = VOCAL_RANGES[self.range_key]
        raw_song = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=tempo_scale)
        if self.auto_fit and transpose_st == 0 and self.range_key != "auto":
            transpose_st = compute_auto_transpose(raw_song, prof)
        song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=tempo_scale)

        renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
        engine = RealtimeBackingEngine(
            song,
            prof,
            speaker_safe=self.speaker_safe,
            metronome=self.args.metronome,
        )

        tracker = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
        tracker.set_speaker_safe(self.speaker_safe)
        tracker.noise_floor_rms = self.cal_noise_floor_rms
        tracker.bleed_ratio = self.cal_bleed_ratio

        perf = VocalPerformanceTracker(song, octave_free=self.octave_free)
        return song, renderer, engine, tracker, perf

    def _run_calibration_wizard(self, existing_sess: Optional[AudioSession] = None) -> None:
        own_sess = False
        sess = existing_sess
        if sess is None:
            if not self.catalog:
                return
            item = self.catalog[self.selected_idx]
            song, _, engine, tr, perf = self._build_session_objects(item["path"], 0, 1.0)
            sess = AudioSession(
                song, None, tr, perf,
                backing_engine=engine,
                backing_gain=self.backing_gain,
                demo_mode=self.demo_mode,
                demo_skill=self.demo_skill,
            )
            sess.paused = True
            sess.start()
            own_sess = True

        was_paused = sess.paused
        sess.paused = True
        step = 1
        done_info = ""

        try:
            while self._window_alive() and step <= 3:
                if step == 1:
                    msg = "Stay quiet for 1.2 seconds..."
                    sub = "Measuring room ambient noise floor."
                elif step == 2:
                    if self.speaker_safe:
                        msg = "Stay quiet while speakers play a short groove..."
                        sub = "Measuring speaker-to-mic acoustic bleed."
                    else:
                        msg = "Headphones mode active - speaker bleed check optional"
                        sub = "Press SPACE to skip."
                else:
                    msg = "Sing a comfortable 'Ahhh' note for 1.5 seconds..."
                    sub = "Finding your natural vocal center & best range profile."

                self._show(render_calibration_frame(step, msg, sub, done_info))
                key = self._poll(30)
                if key == "ESC":
                    break
                if key in ("ENTER", "SPACE"):
                    self._show(render_calibration_frame(step, "Measuring... please hold steady", sub, done_info))
                    self._poll(1)
                    if step == 1:
                        res = sess.run_calibration_step("noise", 1.2)
                        if res.get("ok"):
                            self.cal_noise_floor_rms = float(res["noise_floor_rms"])
                            done_info = f"Noise floor calibrated: {self.cal_noise_floor_rms:.4f}"
                            step = 2
                        else:
                            done_info = str(res.get("reason", "Retry noise calibration"))
                    elif step == 2:
                        if not self.speaker_safe:
                            done_info = "Headphones mode: bleed gate disabled."
                            step = 3
                        else:
                            res = sess.run_calibration_step("bleed", 1.2)
                            if res.get("ok"):
                                self.cal_bleed_ratio = float(res["bleed_ratio"])
                                done_info = f"Bleed gate calibrated: {self.cal_bleed_ratio:.2f}x"
                                step = 3
                            else:
                                done_info = str(res.get("reason", "Retry bleed calibration"))
                    elif step == 3:
                        res = sess.run_calibration_step("voice", 1.5)
                        if res.get("ok"):
                            rec = str(res["recommended_range"])
                            self.range_key = rec
                            prof = VOCAL_RANGES[rec]
                            sess.pitch_tracker.set_range(prof.fmin_hz, prof.fmax_hz)
                            done_info = f"Detected {res['center_note']} -> Range set to {prof.label}"
                            self._show(render_calibration_frame(3, "Calibration Complete!", "All thresholds applied.", done_info))
                            self._poll(1050)
                            step = 4
                        else:
                            done_info = str(res.get("reason", "Keep singing steadily"))
        finally:
            if own_sess:
                sess.stop()
            else:
                sess.paused = was_paused

    def _play_song_session(self, song_path: str) -> str:
        transpose_st = 0
        song, renderer, engine, tracker, perf = self._build_session_objects(song_path, transpose_st, self.tempo_scale)
        transpose_st = song.transpose_st

        arena = SingingArenaRenderer(song, VOCAL_RANGES[self.range_key], self.speaker_safe, self.octave_free)
        sess = AudioSession(
            song, None, tracker, perf,
            backing_engine=engine,
            backing_gain=self.backing_gain,
            demo_mode=self.demo_mode,
            demo_skill=self.demo_skill,
        )
        backend_name = sess.start()
        loop_bar_idx: Optional[int] = None

        try:
            while self._window_alive():
                t_now = sess.current_time_s
                spec_row = engine.get_live_spectrum()

                pf = _safe_get_last_frame(tracker)
                ev = _safe_get_last_eval(sess)
                snap = _safe_perf_snapshot(perf)

                frame = arena.render_frame(
                    t_now, perf, ev, spec_row,
                    mic_rms=getattr(pf, "rms", 0.0),
                    bleed_blocked=getattr(pf, "bleed_blocked", False),
                    vib_hz=snap["last_vibrato_hz"],
                    vib_cents=snap["last_vibrato_cents"],
                    paused=sess.paused,
                    loop_bar_idx=loop_bar_idx,
                    backend_name=backend_name,
                )
                self._show(frame)

                if self._pending_click is not None:
                    cx, cy = self._pending_click
                    self._pending_click = None
                    px1, py1, px2, py2 = PROG_BAR
                    if px1 <= cx <= px2 and (py1 - 12) <= cy <= (py2 + 12):
                        u = clamp((cx - px1) / max(1, px2 - px1), 0.0, 1.0)
                        sess.seek(u * song.total_dur_s)

                key = self._poll(16)
                if sess.finished:
                    break
                if key is None:
                    continue

                if key == "ESC":
                    return "lobby"

                if key == "SPACE":
                    p = sess.toggle_pause()
                    arena.push_toast("Paused" if p else "Playing")

                elif key in ("r", "R"):
                    was_p = sess.paused
                    sess.paused = True
                    preview = renderer.render_phrase_preview(max(0.0, t_now - 0.1), duration_s=4.5)
                    sess.play_preview(preview)
                    arena.push_toast("Playing Electric Piano melody guide...")
                    sess.paused = was_p

                elif key in ("l", "L"):
                    if loop_bar_idx is not None:
                        loop_bar_idx = None
                        sess.set_loop_range(None)
                        arena.push_toast("Bar loop cleared")
                    else:
                        b = perf.active_bar_at(t_now)
                        if b is not None:
                            loop_bar_idx = b.bar_idx
                            sess.set_loop_range((int(b.t0 * SR), int(b.t1 * SR)))
                            arena.push_toast(f"Looping Bar {b.bar_num}")

                elif key in ("o", "O"):
                    self.octave_free = not self.octave_free
                    _safe_set_octave_free(perf, self.octave_free)
                    arena.octave_free = self.octave_free
                    arena.push_toast(f"Pitch Mode: {'Octave-Free' if self.octave_free else 'Exact Octave'}")

                elif key in ("h", "H"):
                    was_p = sess.paused
                    sess.paused = True
                    try:
                        self.speaker_safe = not self.speaker_safe
                        tracker.set_speaker_safe(self.speaker_safe)
                        prof = VOCAL_RANGES[self.range_key]
                        renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
                        engine.reconfigure(song, prof, speaker_safe=self.speaker_safe)
                        sess.reset_stream_buffer(reset_pos=False)
                        arena.set_song(song, prof, self.speaker_safe, self.octave_free, preserve_view=True)
                        arena.push_toast("Mix: " + ("Speaker-Safe" if self.speaker_safe else "Headphones"))
                    finally:
                        sess.paused = was_p

                elif key in ("v", "V"):
                    was_p = sess.paused
                    sess.paused = True
                    try:
                        idx_r = RANGE_ORDER.index(self.range_key)
                        self.range_key = RANGE_ORDER[(idx_r + 1) % len(RANGE_ORDER)]
                        prof = VOCAL_RANGES[self.range_key]
                        tracker.set_range(prof.fmin_hz, prof.fmax_hz)
                        renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
                        engine.reconfigure(song, prof, speaker_safe=self.speaker_safe)
                        sess.reset_stream_buffer(reset_pos=False)
                        arena.set_song(song, prof, self.speaker_safe, self.octave_free, preserve_view=True)
                        arena.push_toast(f"Range: {prof.label}")
                    finally:
                        sess.paused = was_p

                elif key in ("+", "=", "-", "_", "f", "F"):
                    was_p = sess.paused
                    sess.paused = True
                    try:
                        prev_tr = transpose_st
                        if key in ("+", "="):
                            transpose_st = int(clamp(transpose_st + 1, -12, 12))
                        elif key in ("-", "_"):
                            transpose_st = int(clamp(transpose_st - 1, -12, 12))
                        else:
                            base_s = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=self.tempo_scale)
                            transpose_st = compute_auto_transpose(base_s, VOCAL_RANGES[self.range_key])
                        prof = VOCAL_RANGES[self.range_key]
                        song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=self.tempo_scale)
                        renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
                        engine.reconfigure(song, prof, speaker_safe=self.speaker_safe)
                        tracker.reset_buffers()
                        if hasattr(perf, "on_transpose"):
                            perf.on_transpose(transpose_st - prev_tr)
                        sess.set_backing_engine(song, engine, reset_pos=False)
                        arena.set_song(song, prof, self.speaker_safe, self.octave_free)
                        arena.push_toast(f"Key transposed: {transpose_st:+d} semitones")
                    finally:
                        sess.paused = was_p

                elif key in ("t", "T"):
                    was_p = sess.paused
                    sess.paused = True
                    try:
                        for nxt_t in (1.0, 0.85, 0.75):
                            if abs(self.tempo_scale - nxt_t) < 0.04:
                                idx_t = (1.0, 0.85, 0.75).index(nxt_t)
                                self.tempo_scale = (1.0, 0.85, 0.75)[(idx_t + 1) % 3]
                                break
                        else:
                            self.tempo_scale = 1.0
                        prof = VOCAL_RANGES[self.range_key]
                        song = VocalSongCompiler.compile(song_path, transpose_st=transpose_st, tempo_scale=self.tempo_scale)
                        renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
                        engine.reconfigure(song, prof, speaker_safe=self.speaker_safe)
                        loop_bar_idx = None
                        tracker.reset_buffers()
                        sess.set_backing_engine(song, engine, reset_pos=True)
                        arena.set_song(song, prof, self.speaker_safe, self.octave_free)
                        arena.push_toast(f"Tempo: {self.tempo_scale:.2f}x")
                    finally:
                        sess.paused = was_p

                elif key in ("c", "C"):
                    self._run_calibration_wizard(sess)
                    prof = VOCAL_RANGES[self.range_key]
                    renderer = SpeakerSafeBackingRenderer(song, prof, speaker_safe=self.speaker_safe)
                    engine.reconfigure(song, prof, speaker_safe=self.speaker_safe)
                    sess.reset_stream_buffer(reset_pos=False)
                    arena.set_song(song, prof, self.speaker_safe, self.octave_free)

                elif key in ("LEFT", "["):
                    sess.seek(max(0.0, t_now - 4.0))
                elif key in ("RIGHT", "]"):
                    sess.seek(min(song.total_dur_s - 0.5, t_now + 4.0))
        finally:
            sess.stop()

        if not self._window_alive():
            return "quit"

        summ = perf.summary()
        while self._window_alive():
            sc_img, self._hitboxes = render_scorecard_frame(song, summ)
            self._show(sc_img)
            if self._pending_click is not None:
                cx, cy = self._pending_click
                self._pending_click = None
                btn = self._hit(cx, cy)
                if btn == "retry":
                    return "retry"
                if btn == "lobby":
                    return "lobby"
            key = self._poll(30)
            if key in ("ESC", "l", "L"):
                return "lobby"
            if key in ("ENTER", "r", "R"):
                return "retry"
        return "quit"

    def run_interactive(self) -> None:
        if not self.catalog:
            print(f"[ERROR] No valid song JSON files found in {self.songs_dir}")
            print("Run `python3 generate_songs.py` first to create the 5 preloaded songs.")
            return

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_NAME, W, H)
        cv2.setMouseCallback(WIN_NAME, self._on_mouse)

        if self.args.song:
            while self._window_alive():
                act = self._play_song_session(self.catalog[self.selected_idx]["path"])
                if act != "retry":
                    break

        try:
            while self._window_alive():
                lobby_img, self._hitboxes = render_lobby_frame(
                    self.catalog,
                    self.selected_idx,
                    self.range_key,
                    self.speaker_safe,
                    self.octave_free,
                    self.tempo_scale,
                    self.auto_fit,
                    self.demo_mode,
                )
                self._show(lobby_img)

                if self._pending_dblclick is not None:
                    dx, dy = self._pending_dblclick
                    self._pending_dblclick = None
                    dhit = self._hit(dx, dy)
                    if dhit is not None and dhit.startswith("song_"):
                        self.selected_idx = int(dhit.split("_")[1])
                        while self._window_alive():
                            act = self._play_song_session(self.catalog[self.selected_idx]["path"])
                            if act != "retry":
                                break
                        continue

                if self._pending_click is not None:
                    cx, cy = self._pending_click
                    self._pending_click = None
                    hit = self._hit(cx, cy)
                    if hit is not None:
                        if hit.startswith("song_"):
                            self.selected_idx = int(hit.split("_")[1])
                        elif hit == "toggle_range":
                            self.range_key = RANGE_ORDER[(RANGE_ORDER.index(self.range_key) + 1) % len(RANGE_ORDER)]
                        elif hit == "toggle_audio":
                            self.speaker_safe = not self.speaker_safe
                        elif hit == "toggle_oct":
                            self.octave_free = not self.octave_free
                        elif hit == "toggle_fit":
                            self.auto_fit = not self.auto_fit
                        elif hit == "toggle_tempo":
                            self.tempo_scale = {1.0: 0.85, 0.85: 0.75, 0.75: 1.0}.get(round(self.tempo_scale, 2), 1.0)
                        elif hit == "toggle_demo":
                            self.demo_mode = not self.demo_mode
                        elif hit == "btn_cal":
                            self._run_calibration_wizard(None)
                        elif hit == "btn_start":
                            while self._window_alive():
                                act = self._play_song_session(self.catalog[self.selected_idx]["path"])
                                if act != "retry":
                                    break

                key = self._poll(30)
                if key is None:
                    continue
                if key == "ESC":
                    break
                elif key in ("UP", "w", "W"):
                    self.selected_idx = (self.selected_idx - 1) % len(self.catalog)
                elif key in ("DOWN", "s", "S"):
                    self.selected_idx = (self.selected_idx + 1) % len(self.catalog)
                elif key in ("v", "V"):
                    self.range_key = RANGE_ORDER[(RANGE_ORDER.index(self.range_key) + 1) % len(RANGE_ORDER)]
                elif key in ("h", "H"):
                    self.speaker_safe = not self.speaker_safe
                elif key in ("o", "O"):
                    self.octave_free = not self.octave_free
                elif key in ("f", "F"):
                    self.auto_fit = not self.auto_fit
                elif key in ("t", "T"):
                    self.tempo_scale = {1.0: 0.85, 0.85: 0.75, 0.75: 1.0}.get(round(self.tempo_scale, 2), 1.0)
                elif key in ("d", "D"):
                    self.demo_mode = not self.demo_mode
                elif key in ("c", "C"):
                    self._run_calibration_wizard(None)
                elif key in ("ENTER", "SPACE"):
                    while self._window_alive():
                        act = self._play_song_session(self.catalog[self.selected_idx]["path"])
                        if act != "retry":
                            break
        finally:
            cv2.destroyAllWindows()


# ==============================================================================
# HEADLESS VALIDATION, SNAPSHOT & DEMO VIDEO CLI
# ==============================================================================

def _resolve_song_path(args: argparse.Namespace) -> str:
    if args.song:
        return os.path.abspath(args.song)
    cat = discover_song_catalog(os.path.abspath(args.songs_dir))
    if not cat:
        raise FileNotFoundError(f"No song JSONs found in {args.songs_dir}")
    return cat[0]["path"]


def render_snapshot(args: argparse.Namespace) -> None:
    song_path = _resolve_song_path(args)
    prof = VOCAL_RANGES[args.range if args.range in VOCAL_RANGES else "auto"]
    song = VocalSongCompiler.compile(song_path, transpose_st=0, tempo_scale=args.tempo)
    if args.auto_fit and prof.key != "auto":
        song = VocalSongCompiler.compile(song_path, transpose_st=compute_auto_transpose(song, prof), tempo_scale=args.tempo)

    engine = RealtimeBackingEngine(song, prof, speaker_safe=not args.headphones, metronome=args.metronome)
    tr = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
    tr.set_speaker_safe(not args.headphones)
    perf = VocalPerformanceTracker(song, octave_free=not args.exact_octave)
    sess = AudioSession(song, None, tr, perf, backing_engine=engine, demo_mode=True, demo_skill=args.demo_skill)

    t_snap = float(clamp(args.t, 0.0, max(0.2, song.total_dur_s - 0.1)))
    t_start = max(0.0, t_snap - 3.0)
    sess.seek(t_start)
    n_blocks = int(((t_snap - t_start) * SR) // 512)
    for _ in range(n_blocks):
        blk, idx0 = sess._pull_output_block(512)
        ref_m = 0.5 * (blk[:, 0] + blk[:, 1])
        mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
        sess._push_mic_and_ref(mic_s, ref_m, idx0)

    arena = SingingArenaRenderer(song, prof, not args.headphones, not args.exact_octave)
    pf = _safe_get_last_frame(tr)
    snap = _safe_perf_snapshot(perf)
    img = arena.render_frame(
        sess.current_time_s, perf, _safe_get_last_eval(sess), engine.get_live_spectrum(),
        mic_rms=getattr(pf, "rms", 0.0),
        bleed_blocked=getattr(pf, "bleed_blocked", False),
        vib_hz=snap["last_vibrato_hz"],
        vib_cents=snap["last_vibrato_cents"],
        backend_name="Offline Snapshot",
    )
    cv2.imwrite(args.snapshot, img)
    print(f"Saved snapshot -> {args.snapshot} (t={sess.current_time_s:.2f}s, score={snap['total_score']})")


def render_demo_video(args: argparse.Namespace) -> None:
    song_path = _resolve_song_path(args)
    prof = VOCAL_RANGES[args.range if args.range in VOCAL_RANGES else "auto"]
    song = VocalSongCompiler.compile(song_path, tempo_scale=args.tempo)
    if args.auto_fit and prof.key != "auto":
        song = VocalSongCompiler.compile(song_path, transpose_st=compute_auto_transpose(song, prof), tempo_scale=args.tempo)
    engine = RealtimeBackingEngine(song, prof, speaker_safe=not args.headphones, metronome=args.metronome)

    tr = YinPitchTracker(SR, 2048, 512, prof.fmin_hz, prof.fmax_hz)
    tr.set_speaker_safe(not args.headphones)
    perf = VocalPerformanceTracker(song, octave_free=not args.exact_octave)
    sess = AudioSession(song, None, tr, perf, backing_engine=engine, demo_mode=True, demo_skill=args.demo_skill)
    arena = SingingArenaRenderer(song, prof, not args.headphones, not args.exact_octave)

    fps = 30
    dur_s = min(song.total_dur_s, float(args.dur))
    n_frames = int(round(dur_s * fps))
    out_path = args.render_demo_video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, float(fps), (W, H))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    mix_out: List[np.ndarray] = []
    acc = 0
    try:
        for f_i in range(n_frames):
            target_samp = int(round((f_i + 1) * SR / float(fps)))
            while acc < target_samp:
                blk, idx0 = sess._pull_output_block(512)
                ref_m = 0.5 * (blk[:, 0] + blk[:, 1])
                mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
                sess._push_mic_and_ref(mic_s, ref_m, idx0)
                mix_out.append(np.clip(blk + np.column_stack((mic_s, mic_s)) * 1.25, -0.98, 0.98))
                acc += 512
            t_cur = min(song.total_dur_s, f_i / float(fps))
            pf = _safe_get_last_frame(tr)
            snap = _safe_perf_snapshot(perf)
            frame = arena.render_frame(
                t_cur, perf, _safe_get_last_eval(sess), engine.get_live_spectrum(),
                mic_rms=getattr(pf, "rms", 0.0),
                bleed_blocked=getattr(pf, "bleed_blocked", False),
                vib_hz=snap["last_vibrato_hz"],
                vib_cents=snap["last_vibrato_cents"],
                backend_name="Demo Video Render",
            )
            vw.write(frame)
    finally:
        vw.release()

    wav_path = os.path.splitext(out_path)[0] + "_audio.wav"
    if mix_out:
        full_a = np.concatenate(mix_out, axis=0)[: int(round(dur_s * SR))]
        _save_stereo_wav(wav_path, full_a, SR)
    summ = perf.summary()
    print(f"Rendered {n_frames} frames -> {out_path} (+ {wav_path}) | Score={summ['score']} Acc={summ['accuracy_pct']:.1f}% Grade={summ['grade']}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive OpenCV Singing & Vocal Solo Coach")
    p.add_argument("song", nargs="?", default=None, help="Optional path to .json song chart")
    p.add_argument("--songs-dir", default="songs", help="Directory containing preloaded .json songs")
    p.add_argument("--range", default="auto", choices=list(RANGE_ORDER), help="Vocal range profile")
    p.add_argument("--headphones", action="store_true", help="Disable speaker-safe isolation & enable full-band mix")
    p.add_argument("--exact-octave", action="store_true", help="Require exact octave matching")
    p.add_argument("--auto-fit", action="store_true", help="Auto-transpose song to vocal range")
    p.add_argument("--tempo", type=float, default=1.0, help="Practice tempo scale (e.g. 0.85)")
    p.add_argument("--backing-gain", type=float, default=0.55, help="Backing playback gain")
    p.add_argument("--metronome", action="store_true", help="Add subtle metronome clicks on every beat")
    p.add_argument("--demo", action="store_true", help="Run with simulated singing driver")
    p.add_argument("--demo-skill", type=float, default=0.90, help="Demo singer pitch accuracy (0.2..1.0)")
    p.add_argument("--validate", action="store_true", help="Validate songs & DSP self-test, then exit")
    p.add_argument("--snapshot", default=None, help="Render a single PNG frame at --t and exit")
    p.add_argument("--t", type=float, default=12.0, help="Timestamp for --snapshot")
    p.add_argument("--render-demo-video", default=None, help="Render an offline MP4 + WAV demo and exit")
    p.add_argument("--dur", type=float, default=12.0, help="Duration in seconds for --render-demo-video")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.validate:
        vtl.run_self_test()
        cat = discover_song_catalog(os.path.abspath(args.songs_dir))
        print(f"Discovered {len(cat)} songs in {args.songs_dir}:")
        for c in cat:
            print(f"  - {c['filename']}: {c['title']} ({c['bpm']:.0f} BPM, {c['n_notes']} notes, range {c['range_str']})")
        return

    if args.snapshot is not None:
        render_snapshot(args)
        return

    if args.render_demo_video is not None:
        render_demo_video(args)
        return

    SingingTrainerApp(args).run_interactive()


if __name__ == "__main__":
    main()
