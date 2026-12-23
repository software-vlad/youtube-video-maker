#!/usr/bin/env python3
"""
PRO GENIUS SYNC STUDIO (High-Speed OpenCV Edition)
==================================================
Ultra-low-latency interactive word-by-word lyric syncer & MP4 generator.
Built completely in OpenCV + Python + NumPy — NO Pygame, NO backend server.

Usage:
    python pro_genius_sync.py song.mp3 lyrics.txt
    python pro_genius_sync.py -a song.mp3 -l lyrics.txt

Generates:
    - [stem]_mapping.json  (exact word, line, and gap timestamp mapping)
    - [stem]_captions.srt  (standard line subtitles)
    - [stem]_captions.lrc  (enhanced word-level karaoke LRC)
    - [stem]_synced.mp4    (song.mp3 + synced captions & reactive visualizer)
"""

import argparse
import bisect
import ctypes
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Optional PIL strictly for anti-aliased TrueType rendering during MP4 export
try:
    from PIL import Image, ImageDraw, ImageFont

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# Optional sample-accurate audio engine with slow-mo speed support
try:
    import sounddevice as sd

    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False


# ==============================================================================
# GLOBAL CONSTANTS
# ==============================================================================
DEFAULT_AUDIO = "song.mp3"
DEFAULT_LYRICS = "lyrics.txt"

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
CAPTION_Y_RATIO = 0.44

UI_W = 1200
UI_H = 720
SAMPLE_RATE = 44100
ZOOM_WINDOW_SEC = 10.0   # +-5 seconds around playhead
WAVE_BIN_HZ = 100        # 10ms waveform resolution


# ==============================================================================
# UTILITIES
# ==============================================================================
def find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return None


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def fmt_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3_600_000
    ms_total %= 3_600_000
    m = ms_total // 60_000
    ms_total %= 60_000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_lrc_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    m = cs_total // 6000
    cs_total %= 6000
    s = cs_total // 100
    cs = cs_total % 100
    return f"{m:02d}:{s:02d}.{cs:02d}"


def sanitize_ascii(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u266a": "*",
        "\u2022": ".",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def read_text_file(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(path, "r", errors="replace") as f:
        return f.read()


# ==============================================================================
# FAST OPENCV + OPTIONAL PIL FONT RENDERING
# ==============================================================================
class CvFontSpec:
    def __init__(self, px_size: int, bold: bool = False):
        self.px_size = px_size
        self.scale = max(0.38, px_size / 31.0)
        self.thickness = max(1, int(round(self.scale * (2.0 if bold else 1.35))))
        self.face = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
        self._size_cache: Dict[str, Tuple[str, int, int]] = {}


class CvDrawProxy:
    """Zero-allocation OpenCV drawing proxy using RGB tuples (converted to BGR)."""

    def __init__(self, img_bgr: np.ndarray):
        self.img = img_bgr

    @staticmethod
    def _bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (int(rgb[2]), int(rgb[1]), int(rgb[0]))

    def rectangle(self, xy, fill=None, outline=None, width=1):
        x1, y1, x2, y2 = [int(v) for v in xy]
        if fill is not None:
            cv2.rectangle(self.img, (x1, y1), (x2, y2), self._bgr(fill), -1)
        if outline is not None:
            cv2.rectangle(self.img, (x1, y1), (x2, y2), self._bgr(outline), max(1, int(width)))

    def rounded_rectangle(self, xy, radius=8, fill=None, outline=None, width=1):
        self.rectangle(xy, fill=fill, outline=outline, width=width)

    def line(self, xy, fill=(255, 255, 255), width=1):
        x1, y1, x2, y2 = [int(v) for v in xy]
        cv2.line(self.img, (x1, y1), (x2, y2), self._bgr(fill), max(1, int(width)))

    def ellipse(self, xy, fill=None, outline=None, width=1):
        x1, y1, x2, y2 = [int(v) for v in xy]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        rx, ry = max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)
        if fill is not None:
            cv2.ellipse(self.img, (cx, cy), (rx, ry), 0, 0, 360, self._bgr(fill), -1, cv2.LINE_AA)
        if outline is not None:
            cv2.ellipse(self.img, (cx, cy), (rx, ry), 0, 0, 360, self._bgr(outline), max(1, int(width)), cv2.LINE_AA)

    @staticmethod
    def _measure_cached(text: str, font: CvFontSpec) -> Tuple[str, int, int]:
        key = text or " "
        cached = font._size_cache.get(key)
        if cached is None:
            s = sanitize_ascii(key) or " "
            (tw, th), _ = cv2.getTextSize(s, font.face, font.scale, font.thickness)
            cached = (s, tw, th)
            if len(font._size_cache) < 4096:
                font._size_cache[key] = cached
        return cached

    def textbbox(self, xy, text: str, font: CvFontSpec):
        _, tw, th = self._measure_cached(text, font)
        x, y = int(xy[0]), int(xy[1])
        return (x, y, x + tw, y + th)

    def text(self, xy, text: str, font: CvFontSpec, fill=(255, 255, 255)):
        if not text:
            return
        s, _, th = self._measure_cached(text, font)
        x, y = int(xy[0]), int(xy[1]) + th
        cv2.putText(self.img, s, (x, y), font.face, font.scale, self._bgr(fill), font.thickness, cv2.LINE_AA)


class FontBank:
    def __init__(self, allow_pil: bool = True):
        self.use_pil = False
        self._fonts: Dict[Tuple[int, bool], object] = {}
        if allow_pil and HAS_PIL:
            self._ttf_regular = self._find_ttf(bold=False)
            self._ttf_bold = self._find_ttf(bold=True) or self._ttf_regular
            if self._ttf_regular is not None:
                self.use_pil = True
            else:
                try:
                    ImageFont.load_default(size=20)
                    self.use_pil = True
                except TypeError:
                    self.use_pil = False

    @staticmethod
    def _find_ttf(bold: bool) -> Optional[str]:
        if bold:
            candidates = [
                "C:/Windows/Fonts/segoeuib.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "C:/Windows/Fonts/calibrib.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/Library/Fonts/Arial Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
        else:
            candidates = [
                "C:/Windows/Fonts/segoeui.ttf",
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/calibri.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/Library/Fonts/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def get(self, size: int, bold: bool = False):
        key = (size, bold)
        if key in self._fonts:
            return self._fonts[key]
        if self.use_pil:
            path = self._ttf_bold if bold else self._ttf_regular
            f = ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)
        else:
            f = CvFontSpec(size, bold=bold)
        self._fonts[key] = f
        return f


def measure_text(draw, text: str, font) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text if text else " ", font=font)
    return max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])


# ==============================================================================
# LYRICS DATA MODEL & PARSER
# ==============================================================================
@dataclass
class WordToken:
    index: int
    line_index: int
    word_in_line: int
    text: str
    ascii_text: str
    start: Optional[float] = None
    end: Optional[float] = None


@dataclass
class LyricLine:
    line_index: int
    stanza_index: int
    words: List[WordToken] = field(default_factory=list)
    raw_text: str = ""
    ascii_text: str = ""


def parse_lyrics(lyrics_text: str, skip_bracket_tags: bool = True) -> Tuple[List[LyricLine], List[WordToken]]:
    lines: List[LyricLine] = []
    words: List[WordToken] = []
    stanza_idx = 0
    line_idx = 0
    word_idx = 0
    saw_line_in_stanza = False

    for raw_line in lyrics_text.replace("\r\n", "\n").split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            if saw_line_in_stanza:
                stanza_idx += 1
                saw_line_in_stanza = False
            continue
        if skip_bracket_tags and re.fullmatch(r"\[[^\]]+\]", stripped):
            if saw_line_in_stanza:
                stanza_idx += 1
                saw_line_in_stanza = False
            continue

        tokens = stripped.split()
        if not tokens:
            continue

        saw_line_in_stanza = True
        raw_joined = " ".join(tokens)
        line_obj = LyricLine(
            line_index=line_idx,
            stanza_index=stanza_idx,
            raw_text=raw_joined,
            ascii_text=sanitize_ascii(raw_joined) or f"Line {line_idx + 1}",
        )
        for wi, tok in enumerate(tokens):
            asc = sanitize_ascii(tok).strip() or f"W{word_idx + 1}"
            wt = WordToken(
                index=word_idx,
                line_index=line_idx,
                word_in_line=wi,
                text=tok,
                ascii_text=asc,
            )
            line_obj.words.append(wt)
            words.append(wt)
            word_idx += 1
        lines.append(line_obj)
        line_idx += 1

    return lines, words


# ==============================================================================
# AUDIO DECODING & LOW-LATENCY PLAYBACK ENGINES (NO Pygame!)
# ==============================================================================
def decode_audio_to_pcm(ffmpeg_exe: str, audio_path: str, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, float]:
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to decode audio with ffmpeg: {err or 'empty output'}")
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    usable = (len(pcm) // 2) * 2
    pcm = pcm[:usable].reshape(-1, 2).copy()
    duration = len(pcm) / float(sample_rate)
    return pcm, duration


class BaseAudioPlayer:
    backend_name = "Base"
    supports_speed = False

    def get_time(self) -> float:
        return 0.0

    def is_playing(self) -> bool:
        return False

    def get_speed(self) -> float:
        return 1.0

    def get_state(self) -> Tuple[float, bool, float]:
        return self.get_time(), self.is_playing(), self.get_speed()

    def play(self):
        pass

    def pause(self):
        pass

    def toggle(self):
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def seek(self, t: float):
        pass

    def set_speed(self, speed: float):
        pass

    def close(self):
        pass


class SoundDevicePlayer(BaseAudioPlayer):
    backend_name = "sounddevice"
    supports_speed = True

    def __init__(self, pcm: np.ndarray, sample_rate: int = SAMPLE_RATE):
        self.pcm = pcm
        self.sr = sample_rate
        self.n_samples = len(pcm)
        self.duration = self.n_samples / float(sample_rate)
        self.lock = threading.Lock()
        self.sample_pos = 0.0
        self.playing = False
        self.speed = 1.0
        self._anchor_sample = 0.0
        self._anchor_wall = 0.0
        self._anchor_speed = 1.0
        self._play_floor_sample = 0.0
        self._last_reported_sample = 0.0
        self._block_ramp = np.arange(512, dtype=np.float64)
        self.stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=2,
            dtype="float32",
            blocksize=512,
            latency="low",
            callback=self._callback,
        )
        self.stream.start()

    def _callback(self, outdata, frames, time_info, status):
        now_cb = time.perf_counter()
        dac_delay = 0.0
        if time_info is not None:
            try:
                cur_t = float(getattr(time_info, "currentTime", 0.0) or 0.0)
                dac_t = float(getattr(time_info, "outputBufferDacTime", 0.0) or 0.0)
                if dac_t > cur_t > 0.0:
                    dac_delay = min(0.50, dac_t - cur_t)
            except Exception:
                dac_delay = 0.0

        with self.lock:
            if not self.playing:
                outdata.fill(0)
                return
            pos = self.sample_pos
            spd = self.speed
            if pos >= self.n_samples:
                self.playing = False
                self._anchor_sample = float(self.n_samples)
                self._anchor_wall = now_cb
                outdata.fill(0)
                return

            cb_start_pos = pos
            if spd == 1.0:
                ipos = int(pos)
                avail = min(frames, self.n_samples - ipos)
                if avail > 0:
                    outdata[:avail] = self.pcm[ipos : ipos + avail]
                if avail < frames:
                    outdata[avail:] = 0
                    self.playing = False
                self.sample_pos = float(ipos + avail)
            else:
                if len(self._block_ramp) != frames:
                    self._block_ramp = np.arange(frames, dtype=np.float64)
                idx_f = pos + self._block_ramp * spd
                valid = idx_f < (self.n_samples - 1)
                outdata.fill(0)
                if np.any(valid):
                    idx_v = idx_f[valid]
                    i0 = idx_v.astype(np.int64)
                    frac = (idx_v - i0)[:, None].astype(np.float32)
                    outdata[valid] = self.pcm[i0] * (1.0 - frac) + self.pcm[i0 + 1] * frac
                new_pos = pos + frames * spd
                if new_pos >= self.n_samples:
                    self.sample_pos = float(self.n_samples)
                    self.playing = False
                else:
                    self.sample_pos = float(new_pos)

            # cb_start_pos reaches the speakers at wall time (now_cb + dac_delay)
            self._anchor_sample = cb_start_pos
            self._anchor_wall = now_cb + dac_delay
            self._anchor_speed = spd

    def _calc_heard_sample_locked(self, now_wall: float) -> float:
        if not self.playing or self._anchor_wall <= 0.0:
            return self._last_reported_sample
        dt = now_wall - self._anchor_wall
        if dt > 0.25:
            dt = 0.25
        heard = self._anchor_sample + dt * self.sr * self._anchor_speed
        if heard < self._play_floor_sample:
            heard = self._play_floor_sample
        if heard < self._last_reported_sample:
            heard = self._last_reported_sample
        if heard > self.n_samples:
            heard = float(self.n_samples)
        self._last_reported_sample = heard
        return heard

    def get_state(self) -> Tuple[float, bool, float]:
        now = time.perf_counter()
        with self.lock:
            s = self._calc_heard_sample_locked(now)
            playing = self.playing
            spd = self.speed
        t = max(0.0, min(self.duration, s / float(self.sr)))
        return t, playing, spd

    def get_time(self) -> float:
        now = time.perf_counter()
        with self.lock:
            s = self._calc_heard_sample_locked(now)
        return max(0.0, min(self.duration, s / float(self.sr)))

    def is_playing(self) -> bool:
        with self.lock:
            return self.playing

    def get_speed(self) -> float:
        with self.lock:
            return self.speed

    def play(self):
        with self.lock:
            if self.sample_pos >= self.n_samples - 1:
                self.sample_pos = 0.0
                self._last_reported_sample = 0.0
            self._play_floor_sample = self.sample_pos
            self._anchor_sample = self.sample_pos
            self._anchor_wall = 0.0
            self._anchor_speed = self.speed
            self._last_reported_sample = self.sample_pos
            self.playing = True

    def pause(self):
        now = time.perf_counter()
        with self.lock:
            cur_heard = self._calc_heard_sample_locked(now)
            self.playing = False
            self.sample_pos = cur_heard
            self._play_floor_sample = cur_heard
            self._anchor_sample = cur_heard
            self._anchor_wall = 0.0
            self._last_reported_sample = cur_heard

    def seek(self, t: float):
        t = max(0.0, min(self.duration, float(t)))
        s = t * self.sr
        with self.lock:
            self.sample_pos = s
            self._play_floor_sample = s
            self._anchor_sample = s
            self._anchor_wall = 0.0
            self._last_reported_sample = s

    def set_speed(self, speed: float):
        with self.lock:
            self.speed = float(speed)

    def close(self):
        with self.lock:
            self.playing = False
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class WinMMPlayer(BaseAudioPlayer):
    """Zero-dependency Windows MCI WAV player with high-res monotonic clock."""

    backend_name = "winmm (Windows MCI)"
    supports_speed = False

    def __init__(self, pcm: np.ndarray, sample_rate: int = SAMPLE_RATE):
        self.duration = len(pcm) / float(sample_rate)
        self.alias = f"pro_genius_{os.getpid()}"
        self.winmm = ctypes.windll.winmm
        self._playing = False
        self._pos = 0.0
        self._max_pos = 0.0
        self._play_wall_start = 0.0
        self._play_audio_start = 0.0
        self._last_sync_poll = 0.0

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        self.wav_path = tmp.name
        tmp.close()

        pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(self.wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_i16.tobytes())

        self._mci(f'open "{self.wav_path}" type waveaudio alias {self.alias}')
        self._mci(f"set {self.alias} time format milliseconds")

    def _mci(self, cmd: str) -> str:
        buf = ctypes.create_unicode_buffer(512)
        self.winmm.mciSendStringW(cmd, buf, 511, 0)
        return buf.value

    def get_time(self) -> float:
        if self._playing:
            now = time.perf_counter()
            est = min(self.duration, self._play_audio_start + (now - self._play_wall_start))
            if est > self._max_pos:
                self._max_pos = est
            self._pos = self._max_pos
            if self._pos >= self.duration:
                self._playing = False
            elif self._pos >= self.duration - 1.0 and (now - self._last_sync_poll >= 0.5):
                # Only poll MCI near end-of-track to avoid 500ms COM/RPC stalls on UI thread
                self._last_sync_poll = now
                mode = self._mci(f"status {self.alias} mode")
                if mode.lower() == "stopped":
                    self._playing = False
        return self._pos

    def get_state(self) -> Tuple[float, bool, float]:
        t = self.get_time()
        return t, self._playing, 1.0

    def is_playing(self) -> bool:
        self.get_time()
        return self._playing

    def play(self):
        if self._pos >= self.duration - 0.05:
            self._pos = 0.0
            self._max_pos = 0.0
        ms = int(self._pos * 1000)
        self._mci(f"play {self.alias} from {ms}")
        now = time.perf_counter()
        self._play_audio_start = self._pos
        self._play_wall_start = now
        self._last_sync_poll = now
        self._max_pos = self._pos
        self._playing = True

    def pause(self):
        self.get_time()
        if self._playing:
            self._mci(f"stop {self.alias}")
        self._playing = False

    def seek(self, t: float):
        was_playing = self._playing
        if was_playing:
            self._mci(f"stop {self.alias}")
        self._pos = max(0.0, min(self.duration, float(t)))
        self._max_pos = self._pos
        self._playing = False
        if was_playing:
            self.play()

    def close(self):
        try:
            self._mci(f"close {self.alias}")
        except Exception:
            pass
        try:
            if os.path.exists(self.wav_path):
                os.remove(self.wav_path)
        except Exception:
            pass


class FFplayPlayer(BaseAudioPlayer):
    backend_name = "ffplay"
    supports_speed = False

    def __init__(self, ffplay_exe: str, audio_path: str, duration: float):
        self.ffplay_exe = ffplay_exe
        self.audio_path = audio_path
        self.duration = duration
        self.proc: Optional[subprocess.Popen] = None
        self._playing = False
        self._pos = 0.0
        self._wall_start = 0.0
        self._audio_start = 0.0

    def _kill_proc(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def get_time(self) -> float:
        if self._playing:
            t = self._audio_start + (time.perf_counter() - self._wall_start)
            if t >= self.duration:
                self._pos = self.duration
                self._playing = False
                self._kill_proc()
            else:
                self._pos = t
        return self._pos

    def get_state(self) -> Tuple[float, bool, float]:
        t = self.get_time()
        return t, self._playing, 1.0

    def is_playing(self) -> bool:
        self.get_time()
        return self._playing

    def play(self):
        self._kill_proc()
        if self._pos >= self.duration - 0.05:
            self._pos = 0.0
        self._audio_start = self._pos
        self._wall_start = time.perf_counter()
        self.proc = subprocess.Popen(
            [
                self.ffplay_exe,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-ss",
                f"{self._pos:.3f}",
                self.audio_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._playing = True

    def pause(self):
        self.get_time()
        self._kill_proc()
        self._playing = False

    def seek(self, t: float):
        was_playing = self._playing
        self._kill_proc()
        self._pos = max(0.0, min(self.duration, float(t)))
        self._playing = False
        if was_playing:
            self.play()

    def close(self):
        self._kill_proc()
        self._playing = False


class SilentClockPlayer(BaseAudioPlayer):
    backend_name = "silent clock"
    supports_speed = True

    def __init__(self, duration: float):
        self.duration = duration
        self._pos = 0.0
        self._playing = False
        self._speed = 1.0
        self._last_tick = time.perf_counter()

    def _update(self):
        now = time.perf_counter()
        if self._playing:
            self._pos += (now - self._last_tick) * self._speed
            if self._pos >= self.duration:
                self._pos = self.duration
                self._playing = False
        self._last_tick = now

    def get_time(self) -> float:
        self._update()
        return self._pos

    def get_state(self) -> Tuple[float, bool, float]:
        self._update()
        return self._pos, self._playing, self._speed

    def is_playing(self) -> bool:
        self._update()
        return self._playing

    def get_speed(self) -> float:
        return self._speed

    def play(self):
        self._update()
        if self._pos >= self.duration - 0.05:
            self._pos = 0.0
        self._playing = True
        self._last_tick = time.perf_counter()

    def pause(self):
        self._update()
        self._playing = False

    def seek(self, t: float):
        self._pos = max(0.0, min(self.duration, float(t)))
        self._last_tick = time.perf_counter()

    def set_speed(self, speed: float):
        self._update()
        self._speed = float(speed)


def create_audio_player(pcm: np.ndarray, audio_path: str, duration: float) -> BaseAudioPlayer:
    if HAS_SOUNDDEVICE:
        try:
            return SoundDevicePlayer(pcm, SAMPLE_RATE)
        except Exception as exc:
            print(f"[Audio] sounddevice init error ({exc}), trying fallback...")

    if sys.platform == "win32":
        try:
            return WinMMPlayer(pcm, SAMPLE_RATE)
        except Exception as exc:
            print(f"[Audio] winmm fallback error ({exc}), trying ffplay...")

    ffplay_exe = shutil.which("ffplay")
    if ffplay_exe:
        return FFplayPlayer(ffplay_exe, audio_path, duration)

    print("[Audio Warning] No audio backend found. Install sounddevice: pip install sounddevice")
    return SilentClockPlayer(duration)


# ==============================================================================
# VECTORIZED WAVEFORM & SPECTRUM FEATURES
# ==============================================================================
def compute_waveform_peaks(pcm: np.ndarray, overview_bins: int = 570) -> Tuple[np.ndarray, np.ndarray]:
    mono = np.abs(pcm.mean(axis=1)).astype(np.float32)
    n = len(mono)

    ov = np.zeros(overview_bins, dtype=np.float32)
    if n > 0:
        edges = np.linspace(0, n, overview_bins + 1, dtype=np.int64)
        for i in range(overview_bins):
            s, e = edges[i], edges[i + 1]
            if e > s:
                ov[i] = float(np.max(mono[s:e]))
    mx = float(np.percentile(ov, 99.5)) if len(ov) else 1.0
    if mx > 1e-6:
        ov = np.clip(ov / mx, 0.0, 1.0)

    step = max(1, SAMPLE_RATE // WAVE_BIN_HZ)
    num_bins = max(1, n // step)
    trimmed = mono[: num_bins * step].reshape(num_bins, step)
    zoom = trimmed.max(axis=1)
    mx_z = float(np.percentile(zoom, 99.5)) if len(zoom) else 1.0
    if mx_z > 1e-6:
        zoom = np.clip(zoom / mx_z, 0.0, 1.0)
    return ov, zoom


def compute_video_spectrum(pcm: np.ndarray, fps: int, duration: float, num_bars: int = 44) -> np.ndarray:
    total_frames = max(1, int(math.ceil(duration * fps)))
    mono = pcm.mean(axis=1).astype(np.float32)
    n_mono = len(mono)
    if n_mono == 0:
        return np.zeros((total_frames, num_bars), dtype=np.float32)

    win = np.hanning(2048).astype(np.float32)
    freqs = np.fft.rfftfreq(2048, d=1.0 / SAMPLE_RATE)
    band_edges = np.geomspace(55.0, 11500.0, num_bars + 1)
    band_proj = np.zeros((len(freqs), num_bars), dtype=np.float32)
    for b in range(num_bars):
        idx = np.where((freqs >= band_edges[b]) & (freqs < band_edges[b + 1]))[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(freqs - band_edges[b])))])
        band_proj[idx, b] = 1.0 / len(idx)

    padded = np.pad(mono, (1024, 1024))
    centers = np.clip((np.arange(total_frames) / float(fps) * SAMPLE_RATE).astype(np.int64), 0, n_mono - 1)
    offsets = np.arange(2048, dtype=np.int64)

    bars = np.zeros((total_frames, num_bars), dtype=np.float32)
    batch = 1024
    for start in range(0, total_frames, batch):
        end = min(total_frames, start + batch)
        c_slice = centers[start:end]
        chunks = padded[c_slice[:, None] + offsets[None, :]] * win[None, :]
        mags = np.abs(np.fft.rfft(chunks, axis=1)).astype(np.float32)
        bars[start:end] = mags @ band_proj

    p98 = float(np.percentile(bars, 98.5)) or 1.0
    bars = np.clip(bars / p98, 0.0, 1.0)
    for f in range(1, total_frames):
        rising = bars[f] > bars[f - 1]
        bars[f] = np.where(rising, 0.35 * bars[f - 1] + 0.65 * bars[f], 0.80 * bars[f - 1] + 0.20 * bars[f])
    return bars


# ==============================================================================
# SYNC ENGINE: CURRENT WORD + NEXT WORD STATE MACHINE
# ==============================================================================
class SyncEngine:
    """
    Mental model:
      - `active_idx`: The CURRENT WORD currently being heard (stays visible while singing).
                      `None` when in intro or during a gap (`G`).
      - `next_idx`:   The NEXT WORD waiting to become CURRENT WORD when you press NEXT WORD.
    """

    def __init__(self, lines: List[LyricLine], words: List[WordToken], duration: float, tap_offset: float = 0.0):
        self.lines = lines
        self.words = words
        self.duration = float(duration)
        self.tap_offset = float(tap_offset)

        self.active_idx: Optional[int] = None
        self.next_idx: int = 0
        self.tapped_times: List[float] = []  # Aligned 1:1 with words[0:next_idx]
        self.seeked_since_last_tap = False
        self.playhead_before_seek = 0.0

        self.version: int = 0
        self.toast_msg = "Slide to start of vocals, press SPACE to play, then tap NEXT WORD when it starts!"
        self.toast_color = (90, 210, 255)  # RGB
        self.toast_until = time.perf_counter() + 9.0
        self.tap_flash_until = 0.0

    @property
    def synced_count(self) -> int:
        return self.next_idx

    @property
    def is_all_done(self) -> bool:
        return self.active_idx is None and self.next_idx >= len(self.words)

    def set_toast(self, msg: str, color=(90, 210, 255), ttl: float = 3.2):
        self.toast_msg = msg
        self.toast_color = color
        self.toast_until = time.perf_counter() + ttl
        self.version += 1

    def notify_seek(self, old_t: float, new_t: float):
        if self.active_idx is not None:
            if not self.seeked_since_last_tap:
                self.playhead_before_seek = old_t
            else:
                self.playhead_before_seek = max(self.playhead_before_seek, old_t)
            self.seeked_since_last_tap = True

    def tap_next_word(self, current_t: float) -> Tuple[bool, bool]:
        """
        Ends CURRENT WORD (if one is active) and turns NEXT WORD into CURRENT WORD.
        If final word is active, ends it and returns (True, True).
        """
        t = max(0.0, min(self.duration, current_t + self.tap_offset))

        # Final word is currently active -> end it cleanly!
        if self.next_idx >= len(self.words):
            if self.active_idx is not None:
                cur_w = self.words[self.active_idx]
                if t < cur_w.start + 0.02:
                    cur_w.end = min(self.duration, cur_w.start + 0.15)
                else:
                    cur_w.end = t
                self.active_idx = None
                self.tap_flash_until = time.perf_counter() + 0.14
                self.version += 1
                return True, True
            self.set_toast("All words already synced! Press [E] to Export MP4.", (80, 255, 145), 3.0)
            return False, False

        cur_w = self.words[self.active_idx] if self.active_idx is not None else None
        prev_closed = self.words[self.next_idx - 1] if (cur_w is None and self.next_idx > 0) else None
        nxt_w = self.words[self.next_idx]

        min_allowed = cur_w.start if cur_w is not None else (prev_closed.end if prev_closed is not None else -1.0)
        if min_allowed is not None and min_allowed >= 0.0:
            if t < min_allowed - 0.010:
                self.set_toast(
                    f"Playhead ({fmt_time(t)}) is before previous word ({fmt_time(min_allowed)})! Seek forward or UNDO.",
                    (255, 130, 80),
                    3.8,
                )
                return False, False
            if t < min_allowed + 0.005:
                t = min(self.duration, min_allowed + 0.005)

        # Close CURRENT WORD if one is playing
        if cur_w is not None:
            dt = t - cur_w.start
            if self.seeked_since_last_tap and dt > 1.2:
                # Slid across empty gap without pressing G
                if self.playhead_before_seek > cur_w.start + 0.15:
                    cur_w.end = min(t, self.playhead_before_seek, cur_w.start + 1.4)
                else:
                    cur_w.end = min(t, cur_w.start + 0.85)
            elif cur_w.line_index != nxt_w.line_index and dt > 2.2:
                cur_w.end = cur_w.start + 1.4
            elif dt > 3.5:
                cur_w.end = cur_w.start + 1.8
            else:
                cur_w.end = t

        # Make NEXT WORD become CURRENT WORD
        nxt_w.start = t
        nxt_w.end = None
        self.tapped_times.append(t)
        self.active_idx = self.next_idx
        self.next_idx += 1
        self.seeked_since_last_tap = False
        self.playhead_before_seek = t
        self.tap_flash_until = time.perf_counter() + 0.14
        self.version += 1

        if self.next_idx == len(self.words):
            self.set_toast("Final word is NOW CURRENT! Press [ENTER] or [G] when it finishes.", (90, 255, 175), 5.0)
        return True, False

    def mark_gap(self, current_t: float) -> Tuple[bool, bool]:
        """Closes CURRENT WORD right now and enters GAP/waiting state."""
        if self.active_idx is None:
            self.set_toast("No active CURRENT WORD (already waiting / in gap).", (170, 180, 205), 2.2)
            return False, False

        cur_w = self.words[self.active_idx]
        end_t = max(cur_w.start + 0.10, min(self.duration, current_t + self.tap_offset))
        cur_w.end = end_t
        was_last = self.next_idx >= len(self.words)
        self.active_idx = None
        self.seeked_since_last_tap = False
        self.version += 1

        if was_last:
            return True, True
        nxt_w = self.words[self.next_idx]
        self.set_toast(
            f"Ended '{cur_w.ascii_text}' @ {fmt_time(end_t)} — skip gap & tap '{nxt_w.ascii_text}' when heard!",
            (255, 200, 70),
            3.5,
        )
        return True, False

    def undo(self, current_t: float) -> Optional[float]:
        # If waiting in gap or finished, reopen the last closed word as CURRENT WORD
        if self.active_idx is None:
            if self.next_idx == 0:
                self.set_toast("Nothing to undo yet.", (170, 180, 205), 2.0)
                return None
            idx = self.next_idx - 1
            w = self.words[idx]
            old_end = w.end
            w.end = None
            self.active_idx = idx
            self.seeked_since_last_tap = False
            rewind_t = max(w.start or 0.0, (old_end - 0.8) if old_end else (w.start or current_t))
            self.version += 1
            self.set_toast(f"Re-opened '{w.ascii_text}' as CURRENT WORD -> {fmt_time(rewind_t)}", (90, 205, 255), 2.5)
            return rewind_t

        # Otherwise undo the currently active word
        k = self.active_idx
        target = self.words[k]
        deleted_start = target.start
        target.start = None
        target.end = None
        if self.tapped_times:
            self.tapped_times.pop()
        self.next_idx = k
        self.seeked_since_last_tap = False

        if k == 0:
            self.active_idx = None
            rewind_t = max(0.0, (deleted_start if deleted_start is not None else current_t) - 1.2)
            self.version += 1
            self.set_toast(f"Undid '{target.ascii_text}' -> jumped to {fmt_time(rewind_t)}", (90, 205, 255), 2.5)
            return rewind_t

        prev = self.words[k - 1]
        if deleted_start is not None and prev.end is not None and (deleted_start - prev.end) > 0.25:
            # Preserve intentional gap before target
            self.active_idx = None
            rewind_t = max(prev.end, deleted_start - 1.5)
        else:
            prev.end = None
            self.active_idx = k - 1
            rewind_t = max(0.0, (prev.start if prev.start is not None else current_t) - 0.6)

        self.version += 1
        self.set_toast(f"Undid '{target.ascii_text}' -> jumped to {fmt_time(rewind_t)}", (90, 205, 255), 2.5)
        return rewind_t

    def jump_to_last_tap_time(self) -> Optional[float]:
        if self.active_idx is not None:
            return self.words[self.active_idx].start
        if self.next_idx > 0:
            w = self.words[self.next_idx - 1]
            return w.end if w.end is not None else w.start
        return None

    def reset_all(self):
        for w in self.words:
            w.start = None
            w.end = None
        self.active_idx = None
        self.next_idx = 0
        self.tapped_times.clear()
        self.seeked_since_last_tap = False
        self.playhead_before_seek = 0.0
        self.version += 1
        self.set_toast("Cleared all word timings.", (255, 130, 90), 2.5)

    def build_finalized_lines(self, fallback_end_t: Optional[float] = None) -> Tuple[List[WordToken], List[Dict]]:
        final_words: List[WordToken] = []
        line_map: Dict[int, List[WordToken]] = {}

        for i in range(self.next_idx):
            w = self.words[i]
            if w.start is None:
                continue
            if w.end is not None:
                end_t = w.end
            elif fallback_end_t is not None and fallback_end_t > w.start + 0.15:
                end_t = min(self.duration, fallback_end_t)
            else:
                end_t = min(self.duration, w.start + 1.4)
            end_t = max(w.start + 0.08, min(self.duration, end_t))
            fw = WordToken(
                index=w.index,
                line_index=w.line_index,
                word_in_line=w.word_in_line,
                text=w.text,
                ascii_text=w.ascii_text,
                start=round(w.start, 4),
                end=round(end_t, 4),
            )
            final_words.append(fw)
            line_map.setdefault(fw.line_index, []).append(fw)

        synced_lines: List[Dict] = []
        for lid in sorted(line_map.keys()):
            wlist = line_map[lid]
            l_start = wlist[0].start
            l_end = wlist[-1].end
            synced_lines.append(
                {
                    "line_index": lid,
                    "stanza_index": self.lines[lid].stanza_index,
                    "text": " ".join(w.text for w in wlist),
                    "ascii_text": " ".join(w.ascii_text for w in wlist),
                    "start": l_start,
                    "end": l_end,
                    "display_end": l_end,
                    "words": wlist,
                }
            )

        for i, sl in enumerate(synced_lines):
            if i + 1 < len(synced_lines):
                nxt_start = synced_lines[i + 1]["start"]
                gap = nxt_start - sl["end"]
                if gap <= 0.70:
                    sl["display_end"] = max(sl["end"], nxt_start - 0.02)
                else:
                    sl["display_end"] = min(sl["end"] + 0.30, nxt_start - 0.05)
            else:
                sl["display_end"] = min(self.duration, sl["end"] + 0.65)

        return final_words, synced_lines


# ==============================================================================
# CAPTION STAGE & VIDEO RENDERING
# ==============================================================================
def wrap_word_tokens(
    draw, tokens: List[WordToken], font, max_width: int, space_w: int = 16, ascii_only: bool = False
) -> List[List[Tuple[WordToken, int]]]:
    rows: List[List[Tuple[WordToken, int]]] = []
    cur_row: List[Tuple[WordToken, int]] = []
    cur_w = 0
    for tok in tokens:
        label = tok.ascii_text if ascii_only else tok.text
        ww, _ = measure_text(draw, label, font)
        add_w = ww if not cur_row else space_w + ww
        if cur_row and (cur_w + add_w) > max_width:
            rows.append(cur_row)
            cur_row = [(tok, ww)]
            cur_w = ww
        else:
            cur_row.append((tok, ww))
            cur_w += add_w
    if cur_row:
        rows.append(cur_row)
    return rows


def find_active_and_next_lines(synced_lines: List[Dict], t: float) -> Tuple[Optional[Dict], Optional[Dict]]:
    active = None
    next_line = None
    for i, sl in enumerate(synced_lines):
        if sl["start"] <= t <= sl["display_end"]:
            active = sl
            if i + 1 < len(synced_lines):
                next_line = synced_lines[i + 1]
            break
        if sl["start"] > t:
            next_line = sl
            break
    return active, next_line


def draw_karaoke_stage(
    draw,
    fonts: FontBank,
    synced_lines: List[Dict],
    t: float,
    box_x1: int,
    box_y1: int,
    box_x2: int,
    box_y2: int,
    big_size: int = 44,
    sub_size: int = 24,
    ascii_only: bool = False,
):
    box_w = box_x2 - box_x1
    box_h = box_y2 - box_y1
    center_y = box_y1 + int(box_h * 0.45)

    active, next_line = find_active_and_next_lines(synced_lines, t)
    font_big = fonts.get(big_size, bold=True)
    font_sub = fonts.get(sub_size, bold=False)
    font_tag = fonts.get(max(14, sub_size - 6), bold=True)

    space_w = max(12, big_size // 3)
    row_step = int(big_size * 1.48)

    if active is not None:
        rows = wrap_word_tokens(
            draw, active["words"], font_big, max_width=box_w - 80, space_w=space_w, ascii_only=ascii_only
        )
        total_h = len(rows) * row_step
        y = center_y - total_h // 2

        for row in rows:
            row_w = sum(ww for _, ww in row) + space_w * (len(row) - 1)
            x = box_x1 + (box_w - row_w) // 2
            for wt, ww in row:
                word_label = wt.ascii_text if ascii_only else wt.text
                if wt.start <= t <= wt.end:
                    pad_x = max(8, big_size // 5)
                    pad_y = max(4, big_size // 9)
                    draw.rounded_rectangle(
                        [x - pad_x, y - pad_y, x + ww + pad_x, y + big_size + pad_y],
                        radius=12,
                        fill=(250, 204, 21),
                    )
                    draw.text((x, y), word_label, font=font_big, fill=(14, 18, 28))
                elif t > wt.end:
                    draw.text((x, y), word_label, font=font_big, fill=(246, 248, 255))
                else:
                    draw.text((x, y), word_label, font=font_big, fill=(135, 148, 178))
                x += ww + space_w
            y += row_step

        if next_line is not None and (next_line["start"] - active["end"]) <= 5.0:
            nxt_txt = next_line["ascii_text"] if ascii_only else next_line["text"]
            nw, _ = measure_text(draw, nxt_txt, font_sub)
            if nw > box_w - 80:
                while len(nxt_txt) > 10 and measure_text(draw, nxt_txt + "...", font_sub)[0] > box_w - 80:
                    nxt_txt = nxt_txt[:-1]
                nxt_txt += "..."
                nw, _ = measure_text(draw, nxt_txt, font_sub)
            draw.text((box_x1 + (box_w - nw) // 2, y + 18), nxt_txt, font=font_sub, fill=(115, 128, 158))
    else:
        if next_line is not None and (next_line["start"] - t) <= 2.4:
            countdown = max(0.0, next_line["start"] - t)
            label = f"UP NEXT IN {countdown:.1f}s"
            lw, _ = measure_text(draw, label, font_tag)
            draw.text((box_x1 + (box_w - lw) // 2, center_y - 48), label, font=font_tag, fill=(250, 204, 21))

            nxt_txt = next_line["ascii_text"] if ascii_only else next_line["text"]
            nw, _ = measure_text(draw, nxt_txt, font_sub)
            if nw > box_w - 80:
                while len(nxt_txt) > 10 and measure_text(draw, nxt_txt + "...", font_sub)[0] > box_w - 80:
                    nxt_txt = nxt_txt[:-1]
                nxt_txt += "..."
                nw, _ = measure_text(draw, nxt_txt, font_sub)
            draw.text((box_x1 + (box_w - nw) // 2, center_y - 12), nxt_txt, font=font_sub, fill=(185, 196, 222))
        else:
            phase = int((t * 3.0) % 3)
            cx = box_x1 + box_w // 2
            cy = center_y
            for di, dx in enumerate((-28, 0, 28)):
                col = (250, 204, 21) if di == phase else (75, 88, 120)
                r = 7 if di == phase else 5
                draw.ellipse([cx + dx - r, cy - r, cx + dx + r, cy + r], fill=col)


# ==============================================================================
# EXPORT: EXACT JSON MAPPING, SRT, LRC & MP4 VIDEO
# ==============================================================================
def write_mapping_files(
    audio_path: str,
    lyrics_path: str,
    duration: float,
    total_words: int,
    final_words: List[WordToken],
    synced_lines: List[Dict],
    out_dir: str,
    stem: str,
) -> Tuple[str, str, str]:
    json_path = os.path.join(out_dir, f"{stem}_mapping.json")
    srt_path = os.path.join(out_dir, f"{stem}_captions.srt")
    lrc_path = os.path.join(out_dir, f"{stem}_captions.lrc")

    # Build complete chronological timeline (words + silent/instrumental gaps)
    timeline_segments: List[Dict] = []
    cursor_t = 0.0
    for w in final_words:
        if w.start - cursor_t > 0.005:
            timeline_segments.append(
                {
                    "type": "gap",
                    "start": round(cursor_t, 4),
                    "end": w.start,
                    "duration": round(w.start - cursor_t, 4),
                }
            )
        timeline_segments.append(
            {
                "type": "word",
                "index": w.index,
                "line_index": w.line_index,
                "word": w.text,
                "start": w.start,
                "end": w.end,
                "duration": round(w.end - w.start, 4),
            }
        )
        cursor_t = max(cursor_t, w.end)
    if duration - cursor_t > 0.005:
        timeline_segments.append(
            {
                "type": "gap",
                "start": round(cursor_t, 4),
                "end": round(duration, 4),
                "duration": round(duration - cursor_t, 4),
            }
        )

    payload = {
        "audio_file": os.path.basename(audio_path),
        "lyrics_file": os.path.basename(lyrics_path),
        "duration_sec": round(duration, 4),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_words": total_words,
        "synced_words": len(final_words),
        "is_complete": len(final_words) == total_words,
        "words": [
            {
                "index": w.index,
                "line_index": w.line_index,
                "word_in_line": w.word_in_line,
                "word": w.text,
                "start": w.start,
                "end": w.end,
                "duration": round(w.end - w.start, 4),
            }
            for w in final_words
        ],
        "lines": [
            {
                "line_index": sl["line_index"],
                "stanza_index": sl["stanza_index"],
                "text": sl["text"],
                "start": sl["start"],
                "end": sl["end"],
                "duration": round(sl["end"] - sl["start"], 4),
                "words": [
                    {
                        "index": w.index,
                        "word": w.text,
                        "start": w.start,
                        "end": w.end,
                        "duration": round(w.end - w.start, 4),
                    }
                    for w in sl["words"]
                ],
            }
            for sl in synced_lines
        ],
        "timeline_segments": timeline_segments,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(srt_path, "w", encoding="utf-8") as f:
        for idx, sl in enumerate(synced_lines, start=1):
            f.write(f"{idx}\n")
            f.write(f"{fmt_srt_time(sl['start'])} --> {fmt_srt_time(sl['end'])}\n")
            f.write(f"{sl['text']}\n\n")

    with open(lrc_path, "w", encoding="utf-8") as f:
        f.write(f"[ti:{stem}]\n")
        for sl in synced_lines:
            line_tag = f"[{fmt_lrc_time(sl['start'])}]"
            word_tags = " ".join(f"<{fmt_lrc_time(w.start)}>{w.text}" for w in sl["words"])
            f.write(f"{line_tag} {word_tags}\n")

    return json_path, srt_path, lrc_path


def make_video_bg_rgb(width: int, height: int) -> np.ndarray:
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, height)[:, None]
    r = (13 + y_norm * 14).astype(np.uint8)
    g = (16 + y_norm * 16).astype(np.uint8)
    b = (28 + y_norm * 24).astype(np.uint8)
    bg[:, :, 0] = r
    bg[:, :, 1] = g
    bg[:, :, 2] = b
    return bg


def export_mp4_video(
    ffmpeg_exe: str,
    audio_path: str,
    pcm: np.ndarray,
    duration: float,
    synced_lines: List[Dict],
    output_mp4: str,
    title: str,
    fps: int = VIDEO_FPS,
) -> bool:
    fonts = FontBank(allow_pil=True)
    w, h = VIDEO_WIDTH, VIDEO_HEIGHT
    total_frames = max(1, int(math.ceil(duration * fps)))
    spectrum = compute_video_spectrum(pcm, fps=fps, duration=duration, num_bars=44)

    bg_rgb = make_video_bg_rgb(w, h)
    bg_pil = Image.fromarray(bg_rgb, mode="RGB") if fonts.use_pil else None
    bg_bgr = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2BGR)

    font_title = fonts.get(22, bold=True)
    font_timer = fonts.get(18, bold=False)

    cap_y_center = int(h * CAPTION_Y_RATIO)
    cap_y1 = max(70, cap_y_center - 170)
    cap_y2 = min(h - 165, cap_y_center + 170)

    def render_frame_bytes(f_idx: int, want_rgb: bool) -> bytes:
        t = min(duration, f_idx / float(fps))
        bars = spectrum[f_idx]

        if fonts.use_pil and bg_pil is not None:
            img = bg_pil.copy()
            draw = ImageDraw.Draw(img)
        else:
            frame_bgr = bg_bgr.copy()
            draw = CvDrawProxy(frame_bgr)

        if title:
            tw, _ = measure_text(draw, title, font_title)
            draw.text(((w - tw) // 2, 28), title, font=font_title, fill=(175, 188, 218))

        draw_karaoke_stage(
            draw,
            fonts,
            synced_lines,
            t,
            box_x1=60,
            box_y1=cap_y1,
            box_x2=w - 60,
            box_y2=cap_y2,
            big_size=48,
            sub_size=26,
            ascii_only=not fonts.use_pil,
        )

        num_bars = len(bars)
        vis_w = w - 220
        step = vis_w / float(num_bars)
        bar_w = max(6, int(step * 0.62))
        base_y = h - 68
        max_bar_h = 84
        x_start = 110
        for bi in range(num_bars):
            bh = max(4, int(bars[bi] * max_bar_h))
            bx1 = int(x_start + bi * step)
            bx2 = bx1 + bar_w
            ratio = bi / max(1, num_bars - 1)
            col = (
                int(60 + ratio * 190),
                int(190 + ratio * 15),
                int(245 - ratio * 200),
            )
            draw.rounded_rectangle([bx1, base_y - bh, bx2, base_y], radius=3, fill=col)

        prog_x1, prog_x2 = 110, w - 110
        prog_y = h - 44
        draw.rounded_rectangle([prog_x1, prog_y, prog_x2, prog_y + 6], radius=3, fill=(42, 50, 72))
        fill_x = prog_x1 + int((prog_x2 - prog_x1) * (t / max(0.01, duration)))
        if fill_x > prog_x1:
            draw.rounded_rectangle([prog_x1, prog_y, fill_x, prog_y + 6], radius=3, fill=(250, 204, 21))

        t_str = f"{fmt_time(t)} / {fmt_time(duration)}"
        draw.text((prog_x1, h - 32), t_str, font=font_timer, fill=(150, 162, 190))

        if fonts.use_pil and bg_pil is not None:
            if not want_rgb:
                return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR).tobytes()
            return img.tobytes()
        else:
            if want_rgb:
                return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).tobytes()
            return frame_bgr.tobytes()

    def show_export_progress(done_frames: int, status_text: str) -> bool:
        prog = np.zeros((150, 620, 3), dtype=np.uint8)
        prog[:, :] = (28, 22, 18)
        pct = min(1.0, done_frames / float(total_frames))
        cv2.putText(prog, status_text, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 240, 255), 2, cv2.LINE_AA)
        cv2.rectangle(prog, (24, 76), (596, 106), (60, 70, 95), 2)
        fill = int(26 + (594 - 26) * pct)
        cv2.rectangle(prog, (26, 78), (fill, 104), (21, 204, 250), -1)
        cv2.putText(
            prog,
            f"{pct * 100:5.1f}%  ({done_frames}/{total_frames} frames)   ESC to cancel",
            (24, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 195, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("Exporting MP4...", prog)
        return (cv2.waitKey(1) & 0xFF) == 27

    pix_fmt = "rgb24" if fonts.use_pil else "bgr24"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        audio_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        output_mp4,
    ]

    cancelled = False
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for f_idx in range(total_frames):
            raw = render_frame_bytes(f_idx, want_rgb=fonts.use_pil)
            proc.stdin.write(raw)
            if f_idx % 12 == 0 or f_idx == total_frames - 1:
                if show_export_progress(f_idx + 1, "Encoding synced MP4 (H.264 + MP3)..."):
                    cancelled = True
                    break
        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        try:
            cv2.destroyWindow("Exporting MP4...")
        except Exception:
            pass
        if cancelled:
            if os.path.exists(output_mp4):
                os.remove(output_mp4)
            return False
        if ret == 0 and os.path.exists(output_mp4):
            return True
        print(f"[Export] ffmpeg pipe failed (code {ret}): {stderr_data}. Trying VideoWriter fallback...")
    except Exception as exc:
        print(f"[Export] Pipe exception ({exc}). Trying VideoWriter fallback...")
        try:
            cv2.destroyWindow("Exporting MP4...")
        except Exception:
            pass

    tmp_vid = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_vid_path = tmp_vid.name
    tmp_vid.close()
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_vid_path, fourcc, float(fps), (w, h))
        for f_idx in range(total_frames):
            bgr_bytes = render_frame_bytes(f_idx, want_rgb=False)
            frame = np.frombuffer(bgr_bytes, dtype=np.uint8).reshape(h, w, 3)
            writer.write(frame)
            if f_idx % 12 == 0 or f_idx == total_frames - 1:
                if show_export_progress(f_idx + 1, "Encoding MP4 (Fallback)..."):
                    cancelled = True
                    break
        writer.release()
        try:
            cv2.destroyWindow("Exporting MP4...")
        except Exception:
            pass
        if cancelled:
            return False

        mux_cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            tmp_vid_path,
            "-i",
            audio_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            output_mp4,
        ]
        res = subprocess.run(mux_cmd, stderr=subprocess.PIPE)
        return res.returncode == 0 and os.path.exists(output_mp4)
    finally:
        if os.path.exists(tmp_vid_path):
            try:
                os.remove(tmp_vid_path)
            except Exception:
                pass


# ==============================================================================
# HIGH-SPEED PURE OPENCV STUDIO UI
# ==============================================================================
@dataclass
class UIButton:
    name: str
    label: str
    rect: Tuple[int, int, int, int]
    bg_bgr: Tuple[int, int, int]
    fg_bgr: Tuple[int, int, int]
    border_bgr: Optional[Tuple[int, int, int]] = None


class ProGeniusStudio:
    WIN_NAME = "Pro Genius Lyrics Sync Studio (OpenCV)"
    SCRUB_RECT = (30, 78, 1170, 128)
    ZOOM_RECT = (30, 146, 1170, 234)
    STAGE_RECT = (30, 294, 1170, 522)
    NEXT_WORD_CARD_RECT = (718, 294, 1170, 414)

    ZOOM_BG_BGR = np.array([38, 24, 19], dtype=np.uint8)
    ZOOM_PAST_BGR = np.array([150, 110, 60], dtype=np.uint8)
    ZOOM_FUTURE_BGR = np.array([225, 185, 70], dtype=np.uint8)

    def __init__(
        self,
        audio_path: str,
        lyrics_path: str,
        ffmpeg_exe: str,
        pcm: np.ndarray,
        duration: float,
        lines: List[LyricLine],
        words: List[WordToken],
        tap_offset: float = 0.0,
        custom_output: Optional[str] = None,
        video_fps: int = VIDEO_FPS,
    ):
        self.audio_path = audio_path
        self.lyrics_path = lyrics_path
        self.ffmpeg_exe = ffmpeg_exe
        self.pcm = pcm
        self.duration = duration
        self.lines = lines
        self.words = words
        self.custom_output = custom_output
        self.video_fps = video_fps

        self.ui_fonts = FontBank(allow_pil=False)
        self.engine = SyncEngine(lines, words, duration, tap_offset=tap_offset)
        self.player = create_audio_player(pcm, audio_path, duration)
        self.overview_peaks, self.zoom_peaks = compute_waveform_peaks(pcm, overview_bins=570)

        self.preview_mode = False
        self.mouse_pos = (0, 0)
        self.drag_target: Optional[str] = None
        self.was_playing_before_drag = False
        self.confirm_reset_until = 0.0
        self.confirm_partial_export_until = 0.0
        self.confirm_quit_until = 0.0
        self.has_exported = False
        self.has_saved_json = False
        self.speeds = [1.0, 0.75, 0.5, 1.25]
        self.speed_idx = 0
        self.dirty = True

        # Rapid double-click tracking (fixes Windows 500ms double-click swallowing)
        self._saw_lbutton_up = True
        self._last_down_wall = 0.0
        self._hovered_target: Optional[str] = None

        # Precomputed integer zoomed waveform + 2px Column LUT (sub-ms blit, zero clip/alloc)
        zx1, zy1, zx2, zy2 = self.ZOOM_RECT
        self._zoom_h = zy2 - zy1
        self._zoom_w = zx2 - zx1
        self._zoom_cols = self._zoom_w // 2
        self._zoom_half_cols = self._zoom_cols // 2
        self._zoom_max_half_h = self._zoom_h // 2 - 5
        z_mid = self._zoom_h // 2
        y_dist_1d = np.abs(np.arange(self._zoom_h, dtype=np.int16) - z_mid)
        zoom_rel_bins = (
            (np.arange(self._zoom_cols, dtype=np.float64) * 2.0 - self._zoom_w / 2.0)
            / (self._zoom_w / ZOOM_WINDOW_SEC)
        ) * WAVE_BIN_HZ
        self._zoom_rel_int_bins = np.round(zoom_rel_bins).astype(np.int64)
        self._zoom_min_rel = int(self._zoom_rel_int_bins[0])
        self._zoom_max_rel = int(self._zoom_rel_int_bins[-1])
        self._zoom_pad = int(ZOOM_WINDOW_SEC * WAVE_BIN_HZ) + 16
        padded_peaks = np.pad(self.zoom_peaks, (self._zoom_pad, self._zoom_pad), mode="constant")
        self._zoom_peaks_h = np.maximum(1, np.round(padded_peaks * self._zoom_max_half_h).astype(np.int16))
        self._zoom_min_center = -self._zoom_min_rel
        self._zoom_max_center = (len(self._zoom_peaks_h) - 1) - self._zoom_max_rel
        self._zoom_idx_buf = np.empty(self._zoom_cols, dtype=np.int64)
        self._zoom_h_buf = np.empty(self._zoom_cols, dtype=np.int16)

        max_h = self._zoom_max_half_h
        self._zoom_past_lut = np.empty((max_h + 1, self._zoom_h, 2, 3), dtype=np.uint8)
        self._zoom_fut_lut = np.empty((max_h + 1, self._zoom_h, 2, 3), dtype=np.uint8)
        self._zoom_past_lut[:] = self.ZOOM_BG_BGR
        self._zoom_fut_lut[:] = self.ZOOM_BG_BGR
        for h_val in range(max_h + 1):
            m = y_dist_1d <= h_val
            self._zoom_past_lut[h_val, m, 0] = self.ZOOM_PAST_BGR
            self._zoom_fut_lut[h_val, m, 0] = self.ZOOM_FUTURE_BGR

        # 3-layer display caches
        self._static_bgr = self._build_static_background()
        self._overview_bgr = self._static_bgr.copy()
        self._panel_bgr = self._static_bgr.copy()
        self._panel_key = None
        self._panel_has_flash = False
        self._panel_has_toast = False
        self._panel_has_reset_confirm = False
        self._last_render_playing = False
        self._rendered_cursor = 0
        self._frame_buf = np.empty_like(self._static_bgr)
        self._zoom_buf_view = (
            self._frame_buf[zy1:zy2, zx1:zx2]
            .reshape(self._zoom_h, self._zoom_cols, 2, 3)
            .transpose(1, 0, 2, 3)
        )
        self._zoom_view_direct = np.shares_memory(self._zoom_buf_view, self._frame_buf)
        if not self._zoom_view_direct:
            self._zoom_buf_view = np.empty((self._zoom_cols, self._zoom_h, 2, 3), dtype=np.uint8)

        # Preview line cache
        self._preview_cache_ver = -1
        self._preview_cache_words: List[WordToken] = []
        self._preview_cache_lines: List[Dict] = []

        # Button text placement cache
        self._btn_text_cache: Dict[Tuple[str, Tuple[int, int, int, int]], Tuple[int, int]] = {}
        self.buttons = self._build_buttons(False, 1.0, time.perf_counter())

    def _build_static_background(self) -> np.ndarray:
        bg = np.zeros((UI_H, UI_W, 3), dtype=np.uint8)
        bg[:, :] = (27, 17, 14)

        cv2.rectangle(bg, (0, 0), (UI_W, 54), (42, 26, 21), -1)
        cv2.line(bg, (0, 54), (UI_W, 54), (90, 58, 45), 1)
        cv2.putText(bg, "PRO GENIUS SYNC STUDIO", (24, 34), cv2.FONT_HERSHEY_DUPLEX, 0.68, (21, 204, 250), 1, cv2.LINE_AA)
        audio_lbl = sanitize_ascii(f"|  {os.path.basename(self.audio_path)}  [{self.player.backend_name}]")
        cv2.putText(bg, audio_lbl, (315, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 175, 160), 1, cv2.LINE_AA)

        cv2.putText(
            bg,
            "FULL SONG TIMELINE  (Click or drag to slide & skip intros / empty gaps)",
            (30, 71),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (190, 160, 145),
            1,
            cv2.LINE_AA,
        )
        sx1, sy1, sx2, sy2 = self.SCRUB_RECT
        cv2.rectangle(bg, (sx1, sy1), (sx2, sy2), (45, 28, 22), -1)
        cv2.rectangle(bg, (sx1, sy1), (sx2, sy2), (98, 68, 55), 1)

        sh = sy2 - sy1
        s_mid = sh // 2
        s_half = sh // 2 - 4
        y_dist = np.abs(np.arange(sh, dtype=np.int16) - s_mid)[:, None]
        h_arr = np.maximum(1, np.round(self.overview_peaks * s_half).astype(np.int16))
        mask = y_dist <= h_arr[None, :]
        ov_patch = bg[sy1:sy2, sx1:sx2:2].copy()
        ov_patch[mask] = (145, 95, 68)
        bg[sy1:sy2, sx1:sx2:2] = ov_patch

        cv2.putText(
            bg,
            "ZOOMED WAVEFORM (+-5s around playhead — fine vocal navigation)",
            (30, 141),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (190, 160, 145),
            1,
            cv2.LINE_AA,
        )
        zx1, zy1, zx2, zy2 = self.ZOOM_RECT
        cv2.rectangle(bg, (zx1, zy1), (zx2, zy2), tuple(int(c) for c in self.ZOOM_BG_BGR), -1)
        cv2.rectangle(bg, (zx1, zy1), (zx2, zy2), (98, 68, 55), 1)

        # Static frame of status box
        cv2.rectangle(bg, (30, 244), (470, 284), (50, 31, 24), -1)
        cv2.rectangle(bg, (30, 244), (470, 284), (86, 58, 48), 1)

        hint = "SPACE: Play/Pause | ENTER or F/N: Switch to Next Word | G: End Word/Gap | A/D or Arrows: +-2s | [/]: +-5s | Z/Bksp: Undo | P: Preview | J: Save JSON | E: Export MP4"
        cv2.putText(bg, hint, (30, 696), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (182, 150, 135), 1, cv2.LINE_AA)
        return bg

    def _sync_overview_ticks(self):
        cur = self.engine.synced_count
        if cur == self._rendered_cursor:
            return
        sx1, sy1, sx2, sy2 = self.SCRUB_RECT
        sw = sx2 - sx1
        dur = max(0.01, self.duration)
        if cur > self._rendered_cursor:
            for i in range(self._rendered_cursor, cur):
                wt = self.words[i]
                if wt.start is not None:
                    tx = sx1 + int((wt.start / dur) * sw)
                    cv2.line(self._overview_bgr, (tx, sy2 - 9), (tx, sy2 - 1), (145, 235, 80), 1)
        else:
            np.copyto(self._overview_bgr, self._static_bgr)
            for i in range(cur):
                wt = self.words[i]
                if wt.start is not None:
                    tx = sx1 + int((wt.start / dur) * sw)
                    cv2.line(self._overview_bgr, (tx, sy2 - 9), (tx, sy2 - 1), (145, 235, 80), 1)
        self._rendered_cursor = cur

    def _get_cached_preview_lines(self, cur_t: float) -> List[Dict]:
        if self._preview_cache_ver != self.engine.version:
            fw, sl = self.engine.build_finalized_lines(fallback_end_t=cur_t)
            self._preview_cache_words = fw
            self._preview_cache_lines = sl
            self._preview_cache_ver = self.engine.version
        elif self.engine.active_idx is not None and self._preview_cache_words and self._preview_cache_lines:
            w = self.words[self.engine.active_idx]
            if w.start is not None:
                if cur_t > w.start + 0.15:
                    end_t = min(self.duration, cur_t)
                else:
                    end_t = min(self.duration, w.start + 1.4)
                end_t = round(max(w.start + 0.08, min(self.duration, end_t)), 4)
                self._preview_cache_words[-1].end = end_t
                last_sl = self._preview_cache_lines[-1]
                last_sl["end"] = end_t
                last_sl["display_end"] = min(self.duration, end_t + 0.65)
        return self._preview_cache_lines

    def _save_mapping_files(self, quiet: bool = False) -> Optional[Tuple[str, str, str]]:
        if self.engine.synced_count == 0:
            if not quiet:
                self.engine.set_toast("Sync at least 1 word before saving JSON!", (255, 120, 80), 3.0)
            return None

        cur_t = self.player.get_time()
        final_words, synced_lines = self.engine.build_finalized_lines(fallback_end_t=cur_t)
        out_dir = os.path.dirname(os.path.abspath(self.audio_path))
        stem = os.path.splitext(os.path.basename(self.audio_path))[0]

        paths = write_mapping_files(
            self.audio_path,
            self.lyrics_path,
            self.duration,
            len(self.words),
            final_words,
            synced_lines,
            out_dir,
            stem,
        )
        self.has_saved_json = True
        json_path, srt_path, lrc_path = paths
        print(f"[Mapping] Saved JSON : {json_path}")
        if not quiet:
            self.engine.set_toast(f"Saved JSON mapping -> {os.path.basename(json_path)}", (80, 255, 160), 4.0)
        return paths

    def seek_to(self, target_t: float):
        old_t = self.player.get_time()
        target_t = max(0.0, min(self.duration, target_t))
        self.engine.notify_seek(old_t, target_t)
        self.player.seek(target_t)
        self.dirty = True

    def skip_by(self, delta: float):
        self.seek_to(self.player.get_time() + delta)

    def cycle_speed(self):
        if not self.player.supports_speed:
            self.engine.set_toast("Speed control requires: pip install sounddevice", (255, 185, 80), 3.0)
            return
        self.speed_idx = (self.speed_idx + 1) % len(self.speeds)
        spd = self.speeds[self.speed_idx]
        self.player.set_speed(spd)
        self.engine.set_toast(f"Playback speed set to {spd:.2f}x", (100, 220, 255), 2.0)

    def _x_to_scrub_time(self, mx: int) -> float:
        x1, _, x2, _ = self.SCRUB_RECT
        ratio = max(0.0, min(1.0, (mx - x1) / float(max(1, x2 - x1))))
        return ratio * self.duration

    def _x_to_zoom_time(self, mx: int, anchor_t: float) -> float:
        x1, _, x2, _ = self.ZOOM_RECT
        cx = (x1 + x2) / 2.0
        px_per_sec = (x2 - x1) / ZOOM_WINDOW_SEC
        return max(0.0, min(self.duration, anchor_t + (mx - cx) / px_per_sec))

    @staticmethod
    def _in_rect(mx: int, my: int, rect: Tuple[int, int, int, int]) -> bool:
        return rect[0] <= mx <= rect[2] and rect[1] <= my <= rect[3]

    def _hit_test_hover(self, mx: int, my: int) -> Optional[str]:
        for btn in self.buttons:
            if self._in_rect(mx, my, btn.rect):
                return btn.name
        if not self.preview_mode and (self.engine.next_idx < len(self.words) or self.engine.active_idx is not None):
            if self._in_rect(mx, my, self.NEXT_WORD_CARD_RECT):
                return "card_next"
        return None

    def _trigger_button(self, name: str, at_time: Optional[float] = None):
        cur_t = at_time if at_time is not None else self.player.get_time()
        if name == "skip_m5":
            self.skip_by(-5.0)
        elif name == "skip_m1":
            self.skip_by(-1.0)
        elif name == "play_pause":
            self.player.toggle()
        elif name == "skip_p1":
            self.skip_by(1.0)
        elif name == "skip_p5":
            self.skip_by(5.0)
        elif name == "next_word":
            changed, finished = self.engine.tap_next_word(cur_t)
            if changed:
                self.has_saved_json = False
                self.has_exported = False
            if finished:
                paths = self._save_mapping_files(quiet=True)
                if paths:
                    self.engine.set_toast(
                        f"All words synced! Auto-saved {os.path.basename(paths[0])} — Press [E] for MP4!",
                        (80, 255, 150),
                        7.0,
                    )
        elif name == "gap":
            changed, finished = self.engine.mark_gap(cur_t)
            if changed:
                self.has_saved_json = False
                self.has_exported = False
            if finished:
                paths = self._save_mapping_files(quiet=True)
                if paths:
                    self.engine.set_toast(
                        f"Final word ended! Auto-saved {os.path.basename(paths[0])} — Press [E] for MP4!",
                        (80, 255, 150),
                        7.0,
                    )
        elif name == "undo":
            rw = self.engine.undo(cur_t)
            if rw is not None:
                self.has_saved_json = False
                self.has_exported = False
                self.player.seek(rw)
        elif name == "jump_last":
            jt = self.engine.jump_to_last_tap_time()
            if jt is None:
                self.engine.set_toast("No word tapped yet.", (160, 175, 200), 2.0)
            else:
                self.player.seek(max(0.0, jt - 0.5))
                self.engine.set_toast(f"Jumped to last tapped spot ({fmt_time(jt)})", (110, 210, 255), 2.2)
        elif name == "speed":
            self.cycle_speed()
        elif name == "preview":
            if self.engine.synced_count == 0:
                self.engine.set_toast("Start at least 1 word first to preview captions!", (255, 185, 80), 2.5)
            else:
                self.preview_mode = not self.preview_mode
                state = "ON (Live Synced Captions)" if self.preview_mode else "OFF (Current/Next Word View)"
                self.engine.set_toast(f"Preview mode: {state}", (185, 140, 255), 2.5)
        elif name == "reset":
            now = time.perf_counter()
            if now < self.confirm_reset_until:
                self.engine.reset_all()
                self.preview_mode = False
                self.has_saved_json = False
                self.has_exported = False
                self.confirm_reset_until = 0.0
            else:
                self.confirm_reset_until = now + 3.0
                self.engine.set_toast("Click [RESET ALL] again within 3s to confirm wipe.", (255, 120, 90), 3.0)
        elif name == "save_json":
            self._save_mapping_files(quiet=False)
        elif name == "export":
            self._handle_export()
        self.dirty = True

    def _handle_export(self):
        if self.engine.synced_count == 0:
            self.engine.set_toast("Sync at least 1 word before exporting!", (255, 110, 90), 3.0)
            return
        now = time.perf_counter()
        if not self.engine.is_all_done and now > self.confirm_partial_export_until:
            if self.engine.next_idx < len(self.words):
                self.confirm_partial_export_until = now + 4.0
                self.engine.set_toast(
                    f"Only {self.engine.synced_count}/{len(self.words)} words synced! Click EXPORT again to export partial.",
                    (255, 195, 70),
                    4.0,
                )
                return

        self.confirm_partial_export_until = 0.0
        cur_t = self.player.get_time()
        if self.player.is_playing():
            self.player.pause()

        if self.engine.active_idx is not None and self.engine.next_idx >= len(self.words):
            self.engine.mark_gap(cur_t)

        final_words, synced_lines = self.engine.build_finalized_lines(fallback_end_t=cur_t)
        out_dir = os.path.dirname(os.path.abspath(self.audio_path))
        stem = os.path.splitext(os.path.basename(self.audio_path))[0]

        json_path, srt_path, lrc_path = write_mapping_files(
            self.audio_path,
            self.lyrics_path,
            self.duration,
            len(self.words),
            final_words,
            synced_lines,
            out_dir,
            stem,
        )
        self.has_saved_json = True
        output_mp4 = self.custom_output if self.custom_output else os.path.join(out_dir, f"{stem}_synced.mp4")
        title = stem.replace("_", " ").replace("-", " ")

        print("\n" + "=" * 60)
        print("[Export] Writing synchronization mapping files...")
        print(f"  Mapping JSON : {json_path}")
        print(f"  SRT Subtitles: {srt_path}")
        print(f"  LRC Subtitles: {lrc_path}")
        print(f"[Export] Rendering video: {output_mp4} ...")
        print("=" * 60)

        ok = export_mp4_video(
            self.ffmpeg_exe,
            self.audio_path,
            self.pcm,
            self.duration,
            synced_lines,
            output_mp4,
            title=title,
            fps=self.video_fps,
        )
        if ok:
            self.has_exported = True
            print(f"[Export] Complete! Saved:\n  {output_mp4}\n")
            self.engine.set_toast(
                f"EXPORTED: {os.path.basename(json_path)} + {os.path.basename(output_mp4)}!",
                (80, 255, 150),
                8.0,
            )
        else:
            print("[Export] Video export cancelled or failed.\n")
            self.engine.set_toast("MP4 export cancelled/failed (JSON mapping was saved).", (255, 130, 90), 5.0)

    def _on_mouse(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)
        now_wall = time.perf_counter()

        # Treat BOTH LBUTTONDOWN and LBUTTONDBLCLK as instant single presses!
        # Windows turns rapid clicks (<500ms apart) into EVENT_LBUTTONDBLCLK.
        is_click_down = False
        if event == cv2.EVENT_LBUTTONDOWN:
            is_click_down = True
            self._saw_lbutton_up = False
            self._last_down_wall = now_wall
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            # On Win32/Qt, LBUTTONUP precedes LBUTTONDBLCLK; on GTK, LBUTTONDBLCLK is an immediate duplicate
            if self._saw_lbutton_up or (now_wall - self._last_down_wall) > 0.025:
                is_click_down = True
                self._saw_lbutton_up = False
                self._last_down_wall = now_wall

        if is_click_down:
            now_audio_t, was_playing, _ = self.player.get_state()
            if self._in_rect(x, y, self.SCRUB_RECT):
                self.drag_target = "scrub"
                self.was_playing_before_drag = was_playing
                if was_playing:
                    self.player.pause()
                self.seek_to(self._x_to_scrub_time(x))
                return
            if self._in_rect(x, y, self.ZOOM_RECT):
                self.drag_target = "zoom"
                self.zoom_drag_anchor = now_audio_t
                self.was_playing_before_drag = was_playing
                if was_playing:
                    self.player.pause()
                self.seek_to(self._x_to_zoom_time(x, self.zoom_drag_anchor))
                return
            for btn in self.buttons:
                if self._in_rect(x, y, btn.rect):
                    self._trigger_button(btn.name, at_time=now_audio_t)
                    return
            if not self.preview_mode and (self.engine.next_idx < len(self.words) or self.engine.active_idx is not None):
                if self._in_rect(x, y, self.NEXT_WORD_CARD_RECT):
                    self._trigger_button("next_word", at_time=now_audio_t)
                    return

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag_target == "scrub":
                self.seek_to(self._x_to_scrub_time(x))
            elif self.drag_target == "zoom":
                self.seek_to(self._x_to_zoom_time(x, self.zoom_drag_anchor))
            else:
                new_hover = self._hit_test_hover(x, y)
                if new_hover != self._hovered_target:
                    self._hovered_target = new_hover
                    self.dirty = True

        elif event == cv2.EVENT_LBUTTONUP:
            self._saw_lbutton_up = True
            if self.drag_target is not None:
                self.drag_target = None
                if self.was_playing_before_drag:
                    self.player.play()
                    self.was_playing_before_drag = False
                self.dirty = True

    def _build_buttons(self, cur_playing: bool, cur_speed: float, now: float) -> List[UIButton]:
        all_done = self.engine.is_all_done
        tap_flash = now < self.engine.tap_flash_until
        spd_lbl = f"SPEED: {cur_speed:.2f}x" if self.player.supports_speed else "SPEED: 1.0x"
        reset_lbl = "CONFIRM?" if now < self.confirm_reset_until else "RESET ALL"
        reset_bg = (45, 45, 165) if now < self.confirm_reset_until else (44, 36, 58)

        if self.engine.next_idx < len(self.words):
            nxt_txt = self.words[self.engine.next_idx].ascii_text
            if len(nxt_txt) > 12:
                nxt_txt = nxt_txt[:11] + ".."
            if self.engine.active_idx is None:
                next_lbl = f"START: '{nxt_txt}' (ENTER/F)"
            else:
                next_lbl = f"NEXT -> '{nxt_txt}' (ENTER/F)"
            next_bg = (110, 185, 42) if tap_flash else (88, 145, 34)
        elif self.engine.active_idx is not None:
            next_lbl = "END FINAL WORD (ENTER/G)"
            next_bg = (110, 185, 42) if tap_flash else (60, 145, 105)
        else:
            next_lbl = "ALL WORDS SYNCED!"
            next_bg = (75, 115, 45)

        return [
            # Row 1 (y: 536..594)
            UIButton("skip_m5", "<< -5s", (30, 536, 128, 594), (66, 42, 34), (250, 230, 220)),
            UIButton("skip_m1", "< -1s", (138, 536, 228, 594), (66, 42, 34), (250, 230, 220)),
            UIButton(
                "play_pause",
                "PAUSE  (SPACE)" if cur_playing else "PLAY   (SPACE)",
                (238, 536, 448, 594),
                (34, 95, 170) if cur_playing else (185, 102, 38),
                (255, 255, 255),
            ),
            UIButton("skip_p1", "+1s >", (458, 536, 548, 594), (66, 42, 34), (250, 230, 220)),
            UIButton("skip_p5", "+5s >>", (558, 536, 656, 594), (66, 42, 34), (250, 230, 220)),
            UIButton("next_word", next_lbl, (674, 536, 988, 594), next_bg, (255, 255, 255), border_bgr=(165, 245, 110)),
            UIButton("gap", "END WORD/GAP (G)", (998, 536, 1170, 594), (28, 112, 168), (235, 250, 255), border_bgr=(21, 204, 250)),
            # Row 2 (y: 606..660)
            UIButton("undo", "UNDO (Z/BKSP)", (30, 606, 175, 660), (68, 44, 48), (255, 225, 235)),
            UIButton("jump_last", "LAST TAP", (185, 606, 340, 660), (68, 44, 34), (255, 220, 185)),
            UIButton("speed", spd_lbl, (350, 606, 480, 660), (68, 44, 34), (250, 230, 210)),
            UIButton(
                "preview",
                "PREVIEW: ON (P)" if self.preview_mode else "PREVIEW (P)",
                (490, 606, 635, 660),
                (175, 58, 118) if self.preview_mode else (76, 46, 44),
                (255, 255, 255),
            ),
            UIButton("reset", reset_lbl, (645, 606, 760, 660), reset_bg, (220, 220, 255)),
            UIButton(
                "save_json",
                "JSON SAVED (J)" if self.has_saved_json else "SAVE JSON (J)",
                (770, 606, 930, 660),
                (55, 120, 65) if self.has_saved_json else (85, 78, 35),
                (255, 255, 255),
                border_bgr=(130, 235, 145) if self.has_saved_json else None,
            ),
            UIButton(
                "export",
                "EXPORT JSON + MP4 (E)",
                (940, 606, 1170, 660),
                (152, 138, 18) if all_done else (112, 98, 26),
                (255, 255, 255),
                border_bgr=(245, 235, 95),
            ),
        ]

    def _rebuild_panel_cache(self, cur_playing: bool, cur_speed: float, now_wall: float, toast_on: bool, flash_on: bool):
        self._sync_overview_ticks()
        self.buttons = self._build_buttons(cur_playing, cur_speed, now_wall)

        pbuf = self._panel_bgr
        np.copyto(pbuf, self._overview_bgr)

        # Static-per-state Status Box (when not actively holding a word)
        if self.engine.active_idx is None:
            if self.engine.next_idx > 0:
                last_w = self.words[self.engine.next_idx - 1]
                stat_str = f"IN GAP | Last: '{last_w.ascii_text}' ({fmt_time(last_w.start)}->{fmt_time(last_w.end or last_w.start)})"
                stat_col = (85, 205, 255)
            else:
                stat_str = "INTRO | Scrub to vocals, play & tap START"
                stat_col = (220, 185, 165)
            cv2.putText(pbuf, stat_str[:48], (42, 269), cv2.FONT_HERSHEY_SIMPLEX, 0.46, stat_col, 1, cv2.LINE_AA)

        # Toast Box
        if toast_on:
            tc = self.engine.toast_color
            tc_bgr = (int(tc[2]), int(tc[1]), int(tc[0]))
            cv2.rectangle(pbuf, (482, 244), (1170, 284), (52, 32, 25), -1)
            cv2.rectangle(pbuf, (482, 244), (1170, 284), tc_bgr, 1)
            cv2.putText(pbuf, sanitize_ascii(self.engine.toast_msg)[:74], (494, 269), cv2.FONT_HERSHEY_SIMPLEX, 0.46, tc_bgr, 1, cv2.LINE_AA)

        # Center Stage static shell / cards
        stx1, sty1, stx2, sty2 = self.STAGE_RECT
        if self.preview_mode:
            cv2.rectangle(pbuf, (stx1, sty1), (stx2, sty2), (34, 20, 16), -1)
            cv2.rectangle(pbuf, (stx1, sty1), (stx2, sty2), (255, 115, 165), 2)
            cv2.putText(pbuf, "LIVE KARAOKE PREVIEW (Press P to return to Syncer)", (stx1 + 20, sty1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 150, 190), 1, cv2.LINE_AA)
        else:
            # LEFT HERO CARD: CURRENT WORD
            cur_border = (145, 245, 80) if flash_on else ((21, 204, 250) if self.engine.active_idx is not None else (110, 82, 65))
            cv2.rectangle(pbuf, (stx1, sty1), (706, 414), (55, 31, 24), -1)
            cv2.rectangle(pbuf, (stx1, sty1), (706, 414), cur_border, 2)

            if self.engine.active_idx is not None:
                cw = self.words[self.engine.active_idx]
                lbl_c = f"CURRENT WORD (DISPLAYED WHILE YOU HEAR IT)   |   Word {cw.index + 1}/{len(self.words)}"
                cv2.putText(pbuf, lbl_c, (48, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 225, 255), 1, cv2.LINE_AA)

                hero_scale = 1.65
                (hw, _), _ = cv2.getTextSize(cw.ascii_text, cv2.FONT_HERSHEY_DUPLEX, hero_scale, 3)
                if hw > 620:
                    hero_scale = max(0.70, 1.65 * (620.0 / float(hw)))
                cv2.putText(pbuf, cw.ascii_text, (48, 386), cv2.FONT_HERSHEY_DUPLEX, hero_scale, (21, 204, 250), 3, cv2.LINE_AA)
            elif self.engine.is_all_done:
                cv2.putText(pbuf, "CURRENT WORD   |   ALL LYRICS COMPLETE!", (48, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 245, 110), 1, cv2.LINE_AA)
                cv2.putText(pbuf, "DONE!", (48, 386), cv2.FONT_HERSHEY_DUPLEX, 1.45, (150, 245, 110), 3, cv2.LINE_AA)
            else:
                mode_lbl = "INTRO / WAITING TO START" if self.engine.next_idx == 0 else "INSTRUMENTAL / GAP (PRESS NEXT WORD WHEN VOCAL STARTS)"
                cv2.putText(pbuf, f"CURRENT WORD  —  {mode_lbl}", (48, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 165, 150), 1, cv2.LINE_AA)
                cv2.putText(pbuf, "[ WAITING / SILENCE ]", (48, 380), cv2.FONT_HERSHEY_DUPLEX, 0.92, (165, 140, 125), 2, cv2.LINE_AA)

            # RIGHT CARD: NEXT WORD (also clickable!)
            card_hovered = self._hovered_target == "card_next"
            has_next_action = self.engine.next_idx < len(self.words) or self.engine.active_idx is not None
            nxt_border = (255, 230, 130) if card_hovered else ((245, 200, 90) if has_next_action else (110, 82, 65))
            nxt_bg = (54, 34, 26) if card_hovered else (44, 27, 21)
            cv2.rectangle(pbuf, (718, sty1), (stx2, 414), nxt_bg, -1)
            cv2.rectangle(pbuf, (718, sty1), (stx2, 414), nxt_border, 2)

            if self.engine.next_idx < len(self.words):
                nxt_w = self.words[self.engine.next_idx]
                nxt_hdr = "NEXT WORD (CLICK CARD or ENTER/F)" if card_hovered else (
                    "NEXT WORD (TAP TO START)" if self.engine.active_idx is None else "NEXT WORD (TAP WHEN HEARD)"
                )
                cv2.putText(pbuf, nxt_hdr, (734, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 215, 140), 1, cv2.LINE_AA)

                nxt_scale = 1.25
                (nw, _), _ = cv2.getTextSize(nxt_w.ascii_text, cv2.FONT_HERSHEY_DUPLEX, nxt_scale, 2)
                if nw > 410:
                    nxt_scale = max(0.60, 1.25 * (410.0 / float(nw)))
                cv2.putText(pbuf, nxt_w.ascii_text, (734, 374), cv2.FONT_HERSHEY_DUPLEX, nxt_scale, (255, 238, 195), 2, cv2.LINE_AA)

                after_words = [
                    self.words[i].ascii_text
                    for i in range(self.engine.next_idx + 1, min(len(self.words), self.engine.next_idx + 5))
                ]
                if after_words:
                    after_str = "Then: " + "  ".join(after_words)
                    while len(after_words) > 1 and cv2.getTextSize(after_str, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] > 415:
                        after_words.pop()
                        after_str = "Then: " + "  ".join(after_words)
                    cv2.putText(pbuf, after_str, (734, 403), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 170, 150), 1, cv2.LINE_AA)
            elif self.engine.active_idx is not None:
                cv2.putText(pbuf, "NEXT WORD", (734, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 235, 180), 1, cv2.LINE_AA)
                cv2.putText(pbuf, "[ END OF LYRICS ]", (734, 368), cv2.FONT_HERSHEY_DUPLEX, 0.78, (170, 235, 180), 2, cv2.LINE_AA)
                cv2.putText(pbuf, "Click here or press ENTER/G when final word ends!", (734, 402), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 225, 185), 1, cv2.LINE_AA)
            else:
                cv2.putText(pbuf, "NEXT WORD", (734, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 145, 130), 1, cv2.LINE_AA)
                cv2.putText(pbuf, "[ ALL SYNCED ]", (734, 372), cv2.FONT_HERSHEY_DUPLEX, 0.85, (150, 245, 110), 2, cv2.LINE_AA)

            # LINE CONTEXT BOX (y: 424..522)
            cv2.rectangle(pbuf, (stx1, 424), (stx2, sty2), (42, 26, 20), -1)
            cv2.rectangle(pbuf, (stx1, 424), (stx2, sty2), (86, 58, 48), 1)

            focus_idx = self.engine.active_idx if self.engine.active_idx is not None else self.engine.next_idx
            if focus_idx < len(self.words):
                focus_w = self.words[focus_idx]
                cur_line = self.lines[focus_w.line_index]
                lx = 50
                ly = 460
                prefix = f"Line {cur_line.line_index + 1}/{len(self.lines)}: "
                cv2.putText(pbuf, prefix, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (185, 150, 135), 1, cv2.LINE_AA)
                lx += cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)[0][0] + 10

                line_words = cur_line.words
                start_wi = max(0, focus_w.word_in_line - 4) if len(line_words) > 11 else 0
                if start_wi > 0:
                    cv2.putText(pbuf, "...", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (165, 140, 130), 1, cv2.LINE_AA)
                    lx += 28

                for wt in line_words[start_wi:]:
                    (ww, wh), _ = cv2.getTextSize(wt.ascii_text, cv2.FONT_HERSHEY_DUPLEX, 0.60, 1)
                    if lx + ww > 1140:
                        cv2.putText(pbuf, "...", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (165, 140, 130), 1, cv2.LINE_AA)
                        break

                    if self.engine.active_idx is not None and wt.index == self.engine.active_idx:
                        cv2.rectangle(pbuf, (lx - 6, ly - wh - 6), (lx + ww + 6, ly + 8), (21, 204, 250), -1)
                        col_bgr = (28, 18, 15)
                    elif wt.index == self.engine.next_idx:
                        cv2.rectangle(pbuf, (lx - 5, ly - wh - 5), (lx + ww + 5, ly + 7), (245, 200, 90), 1)
                        col_bgr = (255, 235, 180)
                    elif wt.index < self.engine.next_idx:
                        col_bgr = (145, 230, 100)
                    else:
                        col_bgr = (195, 168, 150)

                    cv2.putText(pbuf, wt.ascii_text, (lx, ly), cv2.FONT_HERSHEY_DUPLEX, 0.60, col_bgr, 1, cv2.LINE_AA)
                    lx += ww + 14

                if cur_line.line_index + 1 < len(self.lines):
                    nxt_line_txt = f"Next line:  {self.lines[cur_line.line_index + 1].ascii_text}"
                    if len(nxt_line_txt) > 108:
                        nxt_line_txt = nxt_line_txt[:105] + "..."
                    cv2.putText(pbuf, nxt_line_txt, (50, 502), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 140, 125), 1, cv2.LINE_AA)
            else:
                cv2.putText(
                    pbuf,
                    "All words synced! Press [P] to preview, [J] to save JSON, or [E] to Export JSON + MP4!",
                    (50, 464),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (200, 235, 170),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    pbuf,
                    "Tip: Press [Z / Backspace] anytime to reopen or re-tap the last word.",
                    (50, 502),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (185, 155, 140),
                    1,
                    cv2.LINE_AA,
                )

        # Action Buttons (with cached text positioning)
        hovered_name = self._hovered_target
        for btn in self.buttons:
            hovered = btn.name == hovered_name
            bg = (min(255, btn.bg_bgr[0] + 18), min(255, btn.bg_bgr[1] + 18), min(255, btn.bg_bgr[2] + 18)) if hovered else btn.bg_bgr
            outline = btn.border_bgr if btn.border_bgr is not None else ((205, 155, 130) if hovered else (108, 74, 62))
            bx1, by1, bx2, by2 = btn.rect
            cv2.rectangle(pbuf, (bx1, by1), (bx2, by2), bg, -1)
            cv2.rectangle(pbuf, (bx1, by1), (bx2, by2), outline, 2 if btn.border_bgr else 1)

            pos_key = (btn.label, btn.rect)
            pos = self._btn_text_cache.get(pos_key)
            if pos is None:
                (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                pos = (bx1 + (bx2 - bx1 - tw) // 2, by1 + (by2 - by1 + th) // 2)
                if len(self._btn_text_cache) < 512:
                    self._btn_text_cache[pos_key] = pos
            cv2.putText(pbuf, btn.label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.46, btn.fg_bgr, 1, cv2.LINE_AA)

    def render_frame(self) -> np.ndarray:
        cur_t, cur_playing, cur_speed = self.player.get_state()
        now_wall = time.perf_counter()

        flash_on = now_wall < self.engine.tap_flash_until
        toast_on = (now_wall < self.engine.toast_until) and bool(self.engine.toast_msg)
        reset_confirm_on = now_wall < self.confirm_reset_until

        panel_key = (
            self.engine.version,
            cur_playing,
            round(cur_speed, 2),
            self.preview_mode,
            self._hovered_target,
            flash_on,
            toast_on,
            reset_confirm_on,
            self.has_saved_json,
            self.has_exported,
        )
        if panel_key != self._panel_key:
            self._rebuild_panel_cache(cur_playing, cur_speed, now_wall, toast_on, flash_on)
            self._panel_key = panel_key

        self._panel_has_flash = flash_on
        self._panel_has_toast = toast_on
        self._panel_has_reset_confirm = reset_confirm_on
        self._last_render_playing = cur_playing

        buf = self._frame_buf
        np.copyto(buf, self._panel_bgr)

        # 1. Header progress & timer
        prog_str = f"Words: {self.engine.synced_count}/{len(self.words)}   |   {fmt_time(cur_t)} / {fmt_time(self.duration)}"
        (pw, _), _ = cv2.getTextSize(prog_str, cv2.FONT_HERSHEY_DUPLEX, 0.50, 1)
        cv2.putText(buf, prog_str, (UI_W - pw - 24, 34), cv2.FONT_HERSHEY_DUPLEX, 0.50, (255, 230, 215), 1, cv2.LINE_AA)

        # 2. Full timeline playhead needle
        sx1, sy1, sx2, sy2 = self.SCRUB_RECT
        ph_x = sx1 + int((cur_t / max(0.01, self.duration)) * (sx2 - sx1))
        cv2.line(buf, (ph_x, sy1), (ph_x, sy2), (21, 204, 250), 2)
        cv2.circle(buf, (ph_x, sy1 + 2), 5, (21, 204, 250), -1, cv2.LINE_AA)

        # 3. Sub-ms Precomputed Column-LUT Zoomed Waveform (zero-copy direct write)
        zx1, zy1, zx2, zy2 = self.ZOOM_RECT
        center_bin = int(round(cur_t * WAVE_BIN_HZ)) + self._zoom_pad
        if center_bin < self._zoom_min_center:
            center_bin = self._zoom_min_center
        elif center_bin > self._zoom_max_center:
            center_bin = self._zoom_max_center
        np.add(self._zoom_rel_int_bins, center_bin, out=self._zoom_idx_buf)
        np.take(self._zoom_peaks_h, self._zoom_idx_buf, out=self._zoom_h_buf)

        hc = self._zoom_half_cols
        self._zoom_buf_view[:hc] = self._zoom_past_lut[self._zoom_h_buf[:hc]]
        self._zoom_buf_view[hc:] = self._zoom_fut_lut[self._zoom_h_buf[hc:]]
        if not self._zoom_view_direct:
            buf[zy1:zy2, zx1:zx2] = self._zoom_buf_view.transpose(1, 0, 2, 3).reshape(self._zoom_h, self._zoom_w, 3)

        win_half = ZOOM_WINDOW_SEC * 0.5
        win_start = cur_t - win_half
        win_end = cur_t + win_half
        px_per_sec = self._zoom_w / ZOOM_WINDOW_SEC
        z_cx = zx1 + self._zoom_w // 2

        i_lo = bisect.bisect_left(self.engine.tapped_times, win_start)
        i_hi = bisect.bisect_right(self.engine.tapped_times, win_end)
        last_lbl_end_x = -9999
        prev_mx = -9999
        for i in range(i_lo, i_hi):
            wt = self.words[i]
            mx = int(z_cx + (wt.start - cur_t) * px_per_sec)
            if mx != prev_mx:
                cv2.line(buf, (mx, zy1 + 2), (mx, zy2 - 2), (140, 235, 75), 1)
                prev_mx = mx
            if mx >= last_lbl_end_x:
                lbl = wt.ascii_text[:10]
                cv2.putText(buf, lbl, (mx + 3, zy1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 245, 130), 1, cv2.LINE_AA)
                last_lbl_end_x = mx + 8 * len(lbl) + 6

        cv2.line(buf, (z_cx, zy1), (z_cx, zy2), (21, 204, 250), 2)
        cv2.rectangle(buf, (zx1, zy1), (zx2, zy2), (98, 68, 55), 1)

        # 4. Dynamic Status Timer (only when actively holding a word)
        if self.engine.active_idx is not None:
            cur_w = self.words[self.engine.active_idx]
            held = max(0.0, cur_t - cur_w.start)
            stat_str = f"HEARING NOW: '{cur_w.ascii_text}' @ {fmt_time(cur_w.start)}  ({held:.2f}s)"
            cv2.putText(buf, stat_str[:48], (42, 269), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (21, 204, 250), 1, cv2.LINE_AA)

        # 5. Dynamic Preview Karaoke Stage (sync cards are already cached in _panel_bgr)
        if self.preview_mode:
            stx1, sty1, stx2, sty2 = self.STAGE_RECT
            synced_lines = self._get_cached_preview_lines(cur_t)
            draw_karaoke_stage(
                CvDrawProxy(buf),
                self.ui_fonts,
                synced_lines,
                cur_t,
                stx1 + 20,
                sty1 + 38,
                stx2 - 20,
                sty2 - 12,
                big_size=36,
                sub_size=21,
                ascii_only=True,
            )

        return buf

    @staticmethod
    def _poll_key() -> int:
        if sys.platform == "win32" and hasattr(cv2, "pollKey"):
            return cv2.pollKey()
        return cv2.waitKeyEx(1)

    def _handle_key(self, key: int, now_audio_t: float) -> bool:
        LEFT_KEYS = {2424832, 65361, 63234}
        RIGHT_KEYS = {2555904, 65363, 63235}

        if key in LEFT_KEYS:
            self.skip_by(-2.0)
            return True
        if key in RIGHT_KEYS:
            self.skip_by(2.0)
            return True

        if key == 27:  # ESC
            if self.engine.synced_count > 0 and not self.has_saved_json and not self.has_exported and time.perf_counter() > self.confirm_quit_until:
                self.confirm_quit_until = time.perf_counter() + 3.5
                self.engine.set_toast("Unsaved sync! Press ESC again to quit, J to save JSON, or E for MP4.", (255, 130, 90), 3.5)
                return True
            return False

        if key == 32:  # SPACE
            self._trigger_button("play_pause", at_time=now_audio_t)
        elif key in (13, 10):  # ENTER
            self._trigger_button("next_word", at_time=now_audio_t)
        elif key in (8, 127):  # BACKSPACE
            self._trigger_button("undo", at_time=now_audio_t)
        elif 0 <= key <= 127:
            ch = chr(key).lower()
            if ch in ("f", "n"):
                self._trigger_button("next_word", at_time=now_audio_t)
            elif ch == "g":
                self._trigger_button("gap", at_time=now_audio_t)
            elif ch == "z":
                self._trigger_button("undo", at_time=now_audio_t)
            elif ch in ("a", ","):
                self.skip_by(-2.0)
            elif ch in ("d", "."):
                self.skip_by(2.0)
            elif ch == "[":
                self.skip_by(-5.0)
            elif ch == "]":
                self.skip_by(5.0)
            elif ch == "p":
                self._trigger_button("preview", at_time=now_audio_t)
            elif ch == "s":
                self._trigger_button("speed", at_time=now_audio_t)
            elif ch == "j":
                self._trigger_button("save_json", at_time=now_audio_t)
            elif ch == "e":
                self._trigger_button("export", at_time=now_audio_t)
            elif ch == "q":
                if self.engine.synced_count > 0 and not self.has_saved_json and not self.has_exported and time.perf_counter() > self.confirm_quit_until:
                    self.confirm_quit_until = time.perf_counter() + 3.5
                    self.engine.set_toast("Unsaved sync! Press Q again to quit, J to save JSON, or E for MP4.", (255, 130, 90), 3.5)
                    return True
                return False
        return True

    def run(self):
        winmm_timer_enabled = False
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                winmm_timer_enabled = True
            except Exception:
                pass

        cv2.namedWindow(self.WIN_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(self.WIN_NAME, self.render_frame())
        cv2.setMouseCallback(self.WIN_NAME, self._on_mouse)

        render_interval = 1.0 / 60.0
        last_render_t = 0.0
        last_vis_check_t = 0.0
        self.dirty = True

        try:
            while True:
                # 1. Drain ALL queued keyboard & mouse events immediately (0ms on Windows via pollKey)
                for _ in range(24):
                    key = self._poll_key()
                    if key == -1:
                        break
                    now_audio_t = self.player.get_time()
                    self.dirty = True
                    if not self._handle_key(key, now_audio_t):
                        return

                # 2. Check playing state & timer expirations
                now_wall = time.perf_counter()
                is_playing = self.player.is_playing()
                if self._panel_has_flash and now_wall >= self.engine.tap_flash_until:
                    self.dirty = True
                if self._panel_has_toast and now_wall >= self.engine.toast_until:
                    self.dirty = True
                if self._panel_has_reset_confirm and now_wall >= self.confirm_reset_until:
                    self.dirty = True
                if is_playing != self._last_render_playing:
                    self.dirty = True

                # 3. Render only when dirty OR at 60 FPS during active playback
                rendered = False
                if self.dirty or (is_playing and (now_wall - last_render_t >= render_interval)):
                    if now_wall - last_vis_check_t >= 0.25:
                        last_vis_check_t = now_wall
                        try:
                            if cv2.getWindowProperty(self.WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                                break
                        except Exception:
                            break
                    self.dirty = False
                    frame = self.render_frame()
                    cv2.imshow(self.WIN_NAME, frame)
                    # Immediately flush any events that arrived during imshow
                    for _ in range(8):
                        key = self._poll_key()
                        if key == -1:
                            break
                        now_audio_t = self.player.get_time()
                        self.dirty = True
                        if not self._handle_key(key, now_audio_t):
                            return
                    last_render_t = time.perf_counter()
                    rendered = True
                elif now_wall - last_vis_check_t >= 0.25:
                    last_vis_check_t = now_wall
                    try:
                        if cv2.getWindowProperty(self.WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except Exception:
                        break

                # 4. Zero sleep if new input arrived; 1ms active / 2ms idle polling
                if self.dirty:
                    continue
                if sys.platform == "win32":
                    time.sleep(0.001 if (is_playing or self.drag_target is not None) else 0.002)
                else:
                    if not rendered and not is_playing and self.drag_target is None:
                        time.sleep(0.002)
        finally:
            self.player.close()
            if winmm_timer_enabled:
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


# ==============================================================================
# CLI DISCOVERY & MAIN ENTRY
# ==============================================================================
def resolve_cli_files(
    positional_args: List[str], audio_flag: Optional[str], lyrics_flag: Optional[str]
) -> Tuple[str, str]:
    audio_path = audio_flag
    lyrics_path = lyrics_flag

    audio_exts = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma"}
    lyrics_exts = {".txt", ".lrc", ".srt", ".text"}

    unassigned: List[str] = []
    for arg in positional_args:
        ext = os.path.splitext(arg)[1].lower()
        if ext in audio_exts and audio_path is None:
            audio_path = arg
        elif ext in lyrics_exts and lyrics_path is None:
            lyrics_path = arg
        else:
            unassigned.append(arg)

    for arg in unassigned:
        if audio_path is None:
            audio_path = arg
        elif lyrics_path is None:
            lyrics_path = arg

    if not audio_path:
        audio_path = DEFAULT_AUDIO
    if not lyrics_path:
        lyrics_path = DEFAULT_LYRICS

    return os.path.abspath(audio_path), os.path.abspath(lyrics_path)


def main():
    parser = argparse.ArgumentParser(
        description="Pro Genius Lyrics Sync Studio — High-speed OpenCV word syncer, JSON mapping exporter & MP4 generator"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Audio file (e.g. song.mp3) and lyrics file (e.g. lyrics.txt) in any order",
    )
    parser.add_argument("-a", "--audio", help="Path to audio file (e.g. song.mp3)")
    parser.add_argument("-l", "--lyrics", help="Path to lyrics file (e.g. lyrics.txt)")
    parser.add_argument("-o", "--output", help="Custom output path for exported MP4")
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Optional reaction-time offset in seconds (e.g. -0.05)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=VIDEO_FPS,
        help=f"Framerate of exported MP4 (default: {VIDEO_FPS})",
    )
    parser.add_argument(
        "--keep-brackets",
        action="store_true",
        help="Keep bracket tags like [Chorus] or [Verse 1] instead of filtering them out",
    )

    args = parser.parse_args()
    audio_path, lyrics_path = resolve_cli_files(args.inputs, args.audio, args.lyrics)

    if not os.path.exists(audio_path):
        print(f"\n[Error] Audio file not found:\n  {audio_path}")
        print("\nRun with your files:")
        print("  python pro_genius_sync.py path/to/song.mp3 path/to/lyrics.txt\n")
        sys.exit(1)

    if not os.path.exists(lyrics_path):
        print(f"\n[Error] Lyrics file not found:\n  {lyrics_path}")
        print("\nRun with your files:")
        print("  python pro_genius_sync.py path/to/song.mp3 path/to/lyrics.txt\n")
        sys.exit(1)

    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        print("\n[Error] ffmpeg executable was not found on your system!")
        print("Install imageio-ffmpeg via pip for an automatic bundled ffmpeg:")
        print("  pip install imageio-ffmpeg\n")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("PRO GENIUS SYNC STUDIO (High-Speed OpenCV)")
    print("=" * 60)
    print(f"  Audio Track : {audio_path}")
    print(f"  Lyrics File : {lyrics_path}")

    raw_lyrics = read_text_file(lyrics_path)
    lines, words = parse_lyrics(raw_lyrics, skip_bracket_tags=not args.keep_brackets)

    if not words:
        print(f"[Error] No words found in lyrics file: {lyrics_path}")
        sys.exit(1)

    print(f"  Parsed      : {len(lines)} lines, {len(words)} total words")
    print("  Decoding PCM audio with ffmpeg...")
    pcm, duration = decode_audio_to_pcm(ffmpeg_exe, audio_path, sample_rate=SAMPLE_RATE)
    print(f"  Duration    : {fmt_time(duration)} ({len(pcm)} samples)")
    print("=" * 60)
    print("Opening studio window...\n")

    studio = ProGeniusStudio(
        audio_path=audio_path,
        lyrics_path=lyrics_path,
        ffmpeg_exe=ffmpeg_exe,
        pcm=pcm,
        duration=duration,
        lines=lines,
        words=words,
        tap_offset=args.offset,
        custom_output=args.output,
        video_fps=args.fps,
    )
    studio.run()


if __name__ == "__main__":
    main()
