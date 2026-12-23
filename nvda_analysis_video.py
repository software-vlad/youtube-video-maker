#!/usr/bin/env python3
"""
NVDA Crisis, Analytics & Projections — Pro Motion Graphics Video Generator
==========================================================================
White-canvas, vibrant, chart-first animated documentary & trader video
with bottom synced captions and native macOS TTS (`say`) narration sync.

Takes the ACTUAL .csv files (columns: `unix,price` or `timestamp,close`) as args:

Usage:
  # 1) Fast preview: 14 Full-HD keyframes + 3 Storyboard Contact Sheets
  python3 nvda_pro_video.py nvda_2min.csv nvda_1hr.csv --mode keyframes

  # 2) Full 1920x1080 MP4 with native macOS `say` TTS narration synced to captions:
  python3 nvda_pro_video.py nvda_2min.csv nvda_1hr.csv --mode mp4 --output nvda_pro_video.mp4

  # Optional flags:
  #   --csv-2m path.csv --csv-1h path.csv   (named alternative to positional args)
  #   --voice Samantha --rate 200           (macOS `say` voice & WPM; default = system voice)
  #   --fps 30                              (frame rate for MP4)
  #   --no-tts                              (render silent MP4 using estimated caption timing)
"""

import os
import sys
import math
import time
import wave
import shutil
import tempfile
import datetime
import argparse
import subprocess
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image, ImageDraw, ImageFont
import cv2

try:
    from pilmoji import Pilmoji
    HAS_PILMOJI = True
except ImportError:
    HAS_PILMOJI = False


# ==============================================================================
# 1. STUDIO WHITE & VIBRANT ELECTRIC PALETTE
# ==============================================================================
BG_WHITE      = "#FFFFFF"
BG_SOFT       = "#F8FAFC"
BG_PANEL      = "#F1F5F9"
GRID_LIGHT    = "#E2E8F0"
BORDER_LIGHT  = "#CBD5E1"
INK_DARK      = "#0F172A"
INK_MUTED     = "#475569"
INK_DIM       = "#94A3B8"

EMERALD       = "#00C853"
MINT_SOFT     = "#DCFCE7"
CORAL_RED     = "#FF2E54"
ROSE_SOFT     = "#FFE4E6"
COBALT_BLUE   = "#2563EB"
SKY_SOFT      = "#DBEAFE"
AMBER_GOLD    = "#F59E0B"
AMBER_SOFT    = "#FEF3C7"
VIOLET_QUANT  = "#7C3AED"
VIOLET_SOFT   = "#EDE9FE"
MAGENTA_POP   = "#EC4899"

W_PX, H_PX = 1920, 1080
DPI = 100
FIG_W, FIG_H = W_PX / DPI, H_PX / DPI

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER_LIGHT,
    "axes.linewidth": 1.2,
    "text.color": INK_DARK,
    "axes.labelcolor": INK_MUTED,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "text.parse_math": False,
})


def find_font(bold: bool = True) -> str:
    candidates = [
        # macOS system fonts
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        # Linux system fonts
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""


FONT_BOLD_PATH = find_font(bold=True)
FONT_REG_PATH = find_font(bold=False)


def load_pil_font(size: int, bold: bool = True):
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


# ==============================================================================
# 2. OFFLINE VECTOR EMOJI ENGINE (GUARANTEED VIBRANT RGBA ICONS ON MAC & LINUX)
# ==============================================================================
_EMOJI_CACHE = {}


def get_emoji_rgba(emoji_char: str, size: int = 80) -> Image.Image:
    key = (emoji_char, size)
    if key in _EMOJI_CACHE:
        return _EMOJI_CACHE[key]

    S = size * 2
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = S // 2, S // 2
    r = int(S * 0.42)

    if emoji_char == "🔥":
        pts = [
            (cx, int(S * 0.08)), (int(S * 0.72), int(S * 0.32)), (int(S * 0.85), int(S * 0.58)),
            (int(S * 0.78), int(S * 0.83)), (int(S * 0.50), int(S * 0.93)), (int(S * 0.22), int(S * 0.83)),
            (int(S * 0.15), int(S * 0.56)), (int(S * 0.30), int(S * 0.34)), (int(S * 0.38), int(S * 0.44)),
        ]
        d.polygon(pts, fill=(255, 82, 27, 255))
        d.ellipse([int(S * 0.17), int(S * 0.38), int(S * 0.83), int(S * 0.92)], fill=(255, 108, 0, 255))
        d.polygon([(cx, int(S * 0.08)), (int(S * 0.69), int(S * 0.46)), (int(S * 0.32), int(S * 0.48))], fill=(255, 108, 0, 255))
        d.ellipse([int(S * 0.30), int(S * 0.50), int(S * 0.70), int(S * 0.89)], fill=(255, 208, 0, 255))
        d.polygon([(cx, int(S * 0.28)), (int(S * 0.64), int(S * 0.62)), (int(S * 0.36), int(S * 0.62))], fill=(255, 218, 40, 255))
        d.ellipse([int(S * 0.39), int(S * 0.64), int(S * 0.61), int(S * 0.87)], fill=(255, 248, 175, 255))

    elif emoji_char == "🚀":
        d.polygon([(int(S * 0.12), int(S * 0.88)), (int(S * 0.22), int(S * 0.58)), (int(S * 0.42), int(S * 0.78))], fill=(255, 110, 0, 255))
        d.polygon([(int(S * 0.18), int(S * 0.82)), (int(S * 0.25), int(S * 0.64)), (int(S * 0.36), int(S * 0.75))], fill=(255, 220, 40, 255))
        d.polygon([(int(S * 0.26), int(S * 0.52)), (int(S * 0.16), int(S * 0.66)), (int(S * 0.36), int(S * 0.64))], fill=(255, 46, 84, 255))
        d.polygon([(int(S * 0.48), int(S * 0.74)), (int(S * 0.34), int(S * 0.84)), (int(S * 0.36), int(S * 0.64))], fill=(255, 46, 84, 255))
        d.polygon([
            (int(S * 0.86), int(S * 0.14)), (int(S * 0.76), int(S * 0.44)),
            (int(S * 0.44), int(S * 0.74)), (int(S * 0.26), int(S * 0.56)),
            (int(S * 0.56), int(S * 0.24)),
        ], fill=(241, 245, 249, 255), outline=(15, 23, 42, 255), width=4)
        d.polygon([(int(S * 0.86), int(S * 0.14)), (int(S * 0.78), int(S * 0.36)), (int(S * 0.64), int(S * 0.22))], fill=(255, 46, 84, 255))
        d.ellipse([int(S * 0.48), int(S * 0.34), int(S * 0.66), int(S * 0.52)], fill=(37, 99, 235, 255), outline=(255, 255, 255, 255), width=4)

    elif emoji_char == "😱":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 210, 48, 255), outline=(217, 119, 6, 255), width=4)
        d.chord([cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4], 195, 345, fill=(56, 189, 248, 175))
        d.ellipse([cx - int(r * 0.48), cy - int(r * 0.32), cx - int(r * 0.08), cy + int(r * 0.08)], fill=(255, 255, 255, 255), outline=(15, 23, 42, 255), width=3)
        d.ellipse([cx + int(r * 0.08), cy - int(r * 0.32), cx + int(r * 0.48), cy + int(r * 0.08)], fill=(255, 255, 255, 255), outline=(15, 23, 42, 255), width=3)
        d.ellipse([cx - int(r * 0.32), cy - int(r * 0.18), cx - int(r * 0.20), cy - int(r * 0.06)], fill=(15, 23, 42, 255))
        d.ellipse([cx + int(r * 0.20), cy - int(r * 0.18), cx + int(r * 0.32), cy - int(r * 0.06)], fill=(15, 23, 42, 255))
        d.ellipse([cx - int(r * 0.24), cy + int(r * 0.12), cx + int(r * 0.24), cy + int(r * 0.68)], fill=(127, 29, 29, 255), outline=(15, 23, 42, 255), width=3)
        d.ellipse([cx - r - 4, cy + int(r * 0.1), cx - int(r * 0.52), cy + r], fill=(251, 191, 36, 255), outline=(180, 83, 9, 255), width=3)
        d.ellipse([cx + int(r * 0.52), cy + int(r * 0.1), cx + r + 4, cy + r], fill=(251, 191, 36, 255), outline=(180, 83, 9, 255), width=3)

    elif emoji_char == "📉":
        d.rounded_rectangle([int(S * 0.10), int(S * 0.10), int(S * 0.90), int(S * 0.90)], radius=int(S * 0.15), fill=(255, 241, 242, 255), outline=(255, 46, 84, 255), width=6)
        pts = [(int(S * 0.18), int(S * 0.28)), (int(S * 0.40), int(S * 0.48)), (int(S * 0.54), int(S * 0.36)), (int(S * 0.80), int(S * 0.74))]
        d.line(pts, fill=(255, 46, 84, 255), width=12)
        d.polygon([(int(S * 0.83), int(S * 0.78)), (int(S * 0.64), int(S * 0.76)), (int(S * 0.81), int(S * 0.58))], fill=(255, 46, 84, 255))

    elif emoji_char == "📈":
        d.rounded_rectangle([int(S * 0.10), int(S * 0.10), int(S * 0.90), int(S * 0.90)], radius=int(S * 0.15), fill=(236, 253, 245, 255), outline=(0, 200, 83, 255), width=6)
        pts = [(int(S * 0.18), int(S * 0.74)), (int(S * 0.40), int(S * 0.54)), (int(S * 0.54), int(S * 0.62)), (int(S * 0.80), int(S * 0.26))]
        d.line(pts, fill=(0, 200, 83, 255), width=12)
        d.polygon([(int(S * 0.83), int(S * 0.22)), (int(S * 0.64), int(S * 0.24)), (int(S * 0.81), int(S * 0.42))], fill=(0, 200, 83, 255))

    elif emoji_char == "⚡":
        pts = [(int(S * 0.58), int(S * 0.08)), (int(S * 0.22), int(S * 0.54)), (int(S * 0.48), int(S * 0.54)),
               (int(S * 0.38), int(S * 0.92)), (int(S * 0.78), int(S * 0.44)), (int(S * 0.52), int(S * 0.44))]
        d.polygon(pts, fill=(255, 200, 0, 255), outline=(217, 119, 6, 255), width=4)

    elif emoji_char == "🎯":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 46, 84, 255))
        r2 = int(r * 0.70)
        d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=(255, 255, 255, 255))
        r3 = int(r * 0.42)
        d.ellipse([cx - r3, cy - r3, cx + r3, cy + r3], fill=(255, 46, 84, 255))
        r4 = int(r * 0.18)
        d.ellipse([cx - r4, cy - r4, cx + r4, cy + r4], fill=(255, 210, 0, 255))
        d.line([(cx, cy), (int(S * 0.88), int(S * 0.12))], fill=(37, 99, 235, 255), width=8)
        d.polygon([(int(S * 0.88), int(S * 0.12)), (int(S * 0.76), int(S * 0.10)), (int(S * 0.90), int(S * 0.24))], fill=(0, 200, 83, 255))

    elif emoji_char == "💰":
        d.ellipse([int(S * 0.18), int(S * 0.32), int(S * 0.82), int(S * 0.90)], fill=(250, 204, 21, 255), outline=(180, 83, 9, 255), width=5)
        d.polygon([(int(S * 0.34), int(S * 0.14)), (int(S * 0.66), int(S * 0.14)), (int(S * 0.58), int(S * 0.34)), (int(S * 0.42), int(S * 0.34))], fill=(250, 204, 21, 255), outline=(180, 83, 9, 255), width=4)
        d.rectangle([int(S * 0.36), int(S * 0.31), int(S * 0.64), int(S * 0.38)], fill=(220, 38, 38, 255))
        fnt = load_pil_font(int(S * 0.34), bold=True)
        d.text((cx, int(S * 0.62)), "$", fill=(21, 128, 61, 255), font=fnt, anchor="mm")

    elif emoji_char == "💎":
        d.polygon([(int(S * 0.24), int(S * 0.22)), (int(S * 0.76), int(S * 0.22)), (int(S * 0.92), int(S * 0.44)),
                   (cx, int(S * 0.88)), (int(S * 0.08), int(S * 0.44))], fill=(56, 189, 248, 255), outline=(2, 132, 199, 255), width=4)
        d.polygon([(int(S * 0.34), int(S * 0.22)), (int(S * 0.66), int(S * 0.22)), (int(S * 0.70), int(S * 0.44)), (int(S * 0.30), int(S * 0.44))], fill=(186, 230, 253, 255))
        d.polygon([(int(S * 0.30), int(S * 0.44)), (int(S * 0.70), int(S * 0.44)), (cx, int(S * 0.88))], fill=(14, 165, 233, 255))

    elif emoji_char == "🧲":
        d.arc([int(S * 0.20), int(S * 0.26), int(S * 0.80), int(S * 0.88)], 0, 180, fill=(239, 68, 68, 255), width=int(S * 0.16))
        d.rectangle([int(S * 0.20), int(S * 0.22), int(S * 0.36), int(S * 0.58)], fill=(239, 68, 68, 255))
        d.rectangle([int(S * 0.64), int(S * 0.22), int(S * 0.80), int(S * 0.58)], fill=(239, 68, 68, 255))
        d.rectangle([int(S * 0.20), int(S * 0.16), int(S * 0.36), int(S * 0.30)], fill=(226, 232, 240, 255))
        d.rectangle([int(S * 0.64), int(S * 0.16), int(S * 0.80), int(S * 0.30)], fill=(226, 232, 240, 255))

    elif emoji_char == "🔮":
        d.ellipse([cx - r, cy - r + 6, cx + r, cy + r - 6], fill=(139, 92, 246, 255), outline=(91, 33, 182, 255), width=4)
        d.ellipse([cx - int(r * 0.55), cy - int(r * 0.55), cx + int(r * 0.15), cy + int(r * 0.15)], fill=(221, 214, 254, 180))
        d.rounded_rectangle([int(S * 0.24), int(S * 0.78), int(S * 0.76), int(S * 0.92)], radius=10, fill=(51, 65, 85, 255))

    elif emoji_char == "⚠️":
        d.polygon([(cx, int(S * 0.12)), (int(S * 0.90), int(S * 0.86)), (int(S * 0.10), int(S * 0.86))], fill=(250, 204, 21, 255), outline=(180, 83, 9, 255), width=6)
        d.rectangle([cx - 6, int(S * 0.36), cx + 6, int(S * 0.64)], fill=(15, 23, 42, 255))
        d.ellipse([cx - 7, int(S * 0.70), cx + 7, int(S * 0.80)], fill=(15, 23, 42, 255))

    elif emoji_char == "⏰":
        d.ellipse([cx - r, cy - r + 6, cx + r, cy + r + 6], fill=(239, 68, 68, 255), outline=(185, 28, 28, 255), width=4)
        ri = int(r * 0.76)
        d.ellipse([cx - ri, cy - ri + 6, cx + ri, cy + ri + 6], fill=(255, 255, 255, 255))
        d.line([(cx, cy + 6), (cx, cy - int(r * 0.48))], fill=(15, 23, 42, 255), width=7)
        d.line([(cx, cy + 6), (cx + int(r * 0.40), cy + int(r * 0.20))], fill=(239, 68, 68, 255), width=6)

    elif emoji_char == "🏛️":
        d.polygon([(cx, int(S * 0.14)), (int(S * 0.88), int(S * 0.34)), (int(S * 0.12), int(S * 0.34))], fill=(100, 116, 139, 255), outline=(30, 41, 59, 255), width=4)
        for px in [0.22, 0.42, 0.62, 0.76]:
            d.rectangle([int(S * px) - 6, int(S * 0.34), int(S * px) + 6, int(S * 0.78)], fill=(203, 213, 225, 255), outline=(51, 65, 85, 255), width=2)
        d.rectangle([int(S * 0.10), int(S * 0.78), int(S * 0.90), int(S * 0.90)], fill=(71, 85, 105, 255))

    elif emoji_char == "🧬":
        ys = np.linspace(S * 0.15, S * 0.85, 18)
        for idx, yy in enumerate(ys):
            ph = idx * 0.55
            x1 = cx + math.sin(ph) * (S * 0.24)
            x2 = cx - math.sin(ph) * (S * 0.24)
            col_r = (37, 99, 235, 255) if idx % 2 == 0 else (236, 72, 153, 255)
            d.line([(x1, yy), (x2, yy)], fill=(148, 163, 184, 255), width=4)
            d.ellipse([x1 - 8, yy - 8, x1 + 8, yy + 8], fill=col_r)
            d.ellipse([x2 - 8, yy - 8, x2 + 8, yy + 8], fill=(0, 200, 83, 255))

    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(37, 99, 235, 255))

    out = img.resize((size, size), Image.Resampling.LANCZOS)
    _EMOJI_CACHE[key] = out
    return out


def stamp_emoji_on_ax(ax, emoji_char: str, x: float, y: float, size: int = 44, zoom: float = 0.72, zorder: int = 10):
    arr = np.asarray(get_emoji_rgba(emoji_char, size=size))
    oi = OffsetImage(arr, zoom=zoom)
    ab = AnnotationBbox(oi, (x, y), frameon=False, zorder=zorder)
    ax.add_artist(ab)


# ==============================================================================
# 3. CSV DATA INGESTION & QUANT ANALYTICS ENGINE
# ==============================================================================
def load_csv_series(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    u_col = cols.get("unix") or cols.get("timestamp") or cols.get("time") or cols.get("date")
    p_col = cols.get("price") or cols.get("close") or cols.get("last") or cols.get("value")
    if u_col is None or p_col is None:
        if len(df.columns) >= 2:
            u_col, p_col = df.columns[0], df.columns[1]
        else:
            raise ValueError(f"Could not find unix/price columns in {csv_path}. Columns: {list(df.columns)}")
    out = pd.DataFrame({
        "unix": pd.to_numeric(df[u_col], errors="coerce"),
        "price": pd.to_numeric(df[p_col], errors="coerce"),
    }).dropna().reset_index(drop=True)
    return out


def build_analytics(csv_2min: str, csv_1hr: str) -> dict:
    df_2m_raw = load_csv_series(csv_2min)
    df_1h_raw = load_csv_series(csv_1hr)

    p_intra = df_2m_raw["price"].values.astype(np.float64)
    p_macro = df_1h_raw["price"].values.astype(np.float64)

    # --- 1. Reconstruct 3-Year Daily Bars ---
    unix_1h_diffs = np.diff(df_1h_raw["unix"].values)
    if len(p_macro) >= 5000 and len(unix_1h_diffs) > 10 and np.std(unix_1h_diffs) < 1e-6:
        daily_3y = []
        for i in range(0, len(p_macro), 7):
            c = p_macro[i : min(i + 7, len(p_macro))]
            daily_3y.append({
                "day": i // 7,
                "open": float(c[0]),
                "high": float(c.max()),
                "low": float(c.min()),
                "close": float(c[-1]),
            })
        df_3y = pd.DataFrame(daily_3y)
    else:
        dt_1h = pd.to_datetime(df_1h_raw["unix"], unit="ms", utc=True).dt.tz_convert("America/New_York")
        tmp = pd.DataFrame({"date": dt_1h.dt.date, "price": p_macro})
        grp = tmp.groupby("date", sort=True)["price"]
        df_3y = pd.DataFrame({
            "day": np.arange(grp.ngroups),
            "open": grp.first().values,
            "high": grp.max().values,
            "low": grp.min().values,
            "close": grp.last().values,
        })

    df_3y["sma20"] = df_3y["close"].rolling(20).mean()
    df_3y["std20"] = df_3y["close"].rolling(20).std()
    df_3y["bb_upper"] = df_3y["sma20"] + 2.0 * df_3y["std20"]
    df_3y["bb_lower"] = df_3y["sma20"] - 2.0 * df_3y["std20"]
    df_3y["sma50"] = df_3y["close"].rolling(50).mean()
    df_3y["sma200"] = df_3y["close"].rolling(200).mean()

    delta = df_3y["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    rs = up.ewm(alpha=1 / 14, adjust=False).mean() / down.ewm(alpha=1 / 14, adjust=False).mean()
    df_3y["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    df_3y["cum_max"] = df_3y["high"].cummax()
    df_3y["dd_pct"] = (df_3y["low"] - df_3y["cum_max"]) / df_3y["cum_max"] * 100.0
    df_3y["close_dd_pct"] = (df_3y["close"] - df_3y["close"].cummax()) / df_3y["close"].cummax() * 100.0

    closes = df_3y["close"].values
    rets = np.diff(closes) / closes[:-1]
    years = len(closes) / 252.0
    cagr = ((closes[-1] / closes[0]) ** (1.0 / years)) - 1.0
    ann_vol = np.std(rets) * np.sqrt(252.0)
    sharpe = (cagr - 0.045) / ann_vol
    max_dd = df_3y["close_dd_pct"].min() / 100.0
    calmar = cagr / abs(max_dd)

    crash_troughs = [
        ("Apr '24 (-21.6%)", 84, COBALT_BLUE),
        ("Aug '24 (-29.0%)", 159, VIOLET_QUANT),
        ("Early '25 (-38.5%)", 323, EMERALD),
        ("Spr '26 (-22.0%)", 566, AMBER_GOLD),
    ]
    recovery_paths = []
    for lbl, td, col in crash_troughs:
        if td + 46 <= len(df_3y):
            sub_c = df_3y["close"].iloc[td : td + 46].values
            pct_curve = (sub_c / sub_c[0] - 1.0) * 100.0
            recovery_paths.append((lbl, pct_curve, col))

    # --- 2. Reconstruct 30-Day 2-Minute Tape ---
    unix_2m_diffs = np.diff(df_2m_raw["unix"].values)
    if len(p_intra) == 5850 and len(unix_2m_diffs) > 10 and np.std(unix_2m_diffs) < 1e-6:
        bdays = pd.bdate_range(datetime.date(2026, 10, 5), datetime.date(2026, 11, 13))
        et_times, dates_list = [], []
        for d in bdays:
            t0 = datetime.datetime(d.year, d.month, d.day, 9, 30)
            for b in range(195):
                et_times.append(t0 + datetime.timedelta(minutes=2 * b))
                dates_list.append(d.date())
    else:
        dt_2m = pd.to_datetime(df_2m_raw["unix"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        et_times = dt_2m.tolist()
        dates_list = dt_2m.dt.date.tolist()

    df_intra = pd.DataFrame({"dt_et": et_times, "date": dates_list, "price": p_intra})
    df_intra["bar_in_day"] = df_intra.groupby("date").cumcount()
    df_intra["bucket_30m"] = (df_intra["bar_in_day"] // 15).clip(0, 12)
    df_intra["bar_ret"] = df_intra.groupby("date")["price"].pct_change() * 100.0
    unique_dates = sorted(df_intra["date"].unique())
    split_date = unique_dates[min(18, len(unique_dates) - 1)]
    df_intra["regime"] = np.where(df_intra["date"] < split_date, "Pre-Crisis", "Crisis")

    daily_30 = []
    prev_c = None
    for d, g in df_intra.groupby("date", sort=True):
        o, h, l, c = float(g["price"].iloc[0]), float(g["price"].max()), float(g["price"].min()), float(g["price"].iloc[-1])
        lr = np.diff(np.log(g["price"].values))
        rvol = float(np.std(lr) * np.sqrt(195 * 252) * 100.0) if len(lr) > 2 else 0.0
        gap_pct = ((o - prev_c) / prev_c * 100.0) if prev_c else 0.0
        dod_pct = ((c - prev_c) / prev_c * 100.0) if prev_c else 0.0
        intra_pct = (c - o) / o * 100.0
        daily_30.append({
            "date": d,
            "date_str": d.strftime("%b %d"),
            "open": o, "high": h, "low": l, "close": c,
            "range": h - l, "gap_pct": gap_pct, "dod_pct": dod_pct,
            "intra_pct": intra_pct, "rvol": rvol,
        })
        prev_c = c
    df_d30 = pd.DataFrame(daily_30)

    bins = np.arange(150, 245, 1)
    cats = pd.cut(df_intra["price"], bins=bins)
    prof = cats.value_counts().sort_index()
    mids = np.array([b.mid for b in prof.index])
    counts = prof.values
    poc_price = float(mids[np.argmax(counts)])

    sorted_idx = np.argsort(counts)[::-1]
    cum_bars = np.cumsum(counts[sorted_idx])
    va_mask = cum_bars <= len(df_intra) * 0.70
    va_mids = mids[sorted_idx][va_mask]
    val_price = float(va_mids.min())
    vah_price = float(va_mids.max())

    d_last2 = unique_dates[-2:] if len(unique_dates) >= 2 else unique_dates
    df_thu = df_intra[df_intra["date"] == d_last2[0]].copy().reset_index(drop=True)
    df_fri = df_intra[df_intra["date"] == d_last2[-1]].copy().reset_index(drop=True)
    df_2day = df_intra[df_intra["date"].isin(d_last2)].copy().reset_index(drop=True)
    df_2day["twap"] = df_2day["price"].expanding().mean()

    d_nov3_12 = unique_dates[-10:-1] if len(unique_dates) >= 10 else unique_dates[:-1]
    df_crisis_zoom = df_intra[df_intra["date"].isin(d_nov3_12)].copy().reset_index(drop=True)

    smile = df_intra.groupby(["bucket_30m", "regime"])["bar_ret"].apply(
        lambda s: float(s.dropna().abs().mean())
    ).unstack()

    rng = np.random.default_rng(42)
    n_mc_paths, n_mc_steps = 30, 36
    sig_step = 0.095 / math.sqrt(n_mc_steps)
    mc_paths = np.zeros((n_mc_paths, n_mc_steps + 1))
    mc_paths[:, 0] = df_fri["price"].iloc[-1]
    shocks = rng.normal(0.0, sig_step, size=(n_mc_paths, n_mc_steps))
    for k in range(n_mc_steps):
        mc_paths[:, k + 1] = mc_paths[:, k] * np.exp(shocks[:, k])

    return {
        "p_macro": p_macro,
        "p_intra": p_intra,
        "df_3y": df_3y,
        "df_d30": df_d30,
        "df_intra": df_intra,
        "df_crisis_zoom": df_crisis_zoom,
        "df_thu": df_thu,
        "df_fri": df_fri,
        "df_2day": df_2day,
        "profile_mids": mids,
        "profile_counts": counts,
        "poc": poc_price,
        "val": val_price,
        "vah": vah_price,
        "smile": smile,
        "recovery_paths": recovery_paths,
        "mc_paths": mc_paths,
        "metrics_3y": {
            "cagr": cagr * 100.0,
            "ann_vol": ann_vol * 100.0,
            "sharpe": sharpe,
            "max_dd": max_dd * 100.0,
            "calmar": calmar,
        },
    }


# ==============================================================================
# 4. WHITE STUDIO CHART CANVAS & SYNCED CAPTION COMPOSITOR
# ==============================================================================
@dataclass
class CaptionBeat:
    emoji: str
    tts_text: str
    caption: str
    highlights: List[str]
    accent: str


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def create_white_stage(scene_idx: int, total_scenes: int, tag: str, title: str, accent: str, t: float):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_WHITE)
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG_WHITE)
    bg.set_xlim(0, 1920)
    bg.set_ylim(0, 1080)
    bg.axis("off")

    pill_txt = f"  {scene_idx:02d}/{total_scenes:02d}  •  {tag}  "
    t_pill = bg.text(56, 1022, pill_txt, color=accent, fontsize=12.0, fontweight="bold", ha="left", va="center",
                     bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.45", fc=BG_PANEL, ec=accent, lw=1.6), zorder=4)

    fig.canvas.draw()
    bb_pill = t_pill.get_window_extent(renderer=fig.canvas.get_renderer())
    title_x = max(310.0, bb_pill.x1 + 26.0)

    slide = (1.0 - ease_out_cubic(min(1.0, t * 3.0))) * 14.0
    bg.text(title_x, 1022 + slide * 0.2, title, color=INK_DARK, fontsize=23.5, fontweight="bold", ha="left", va="center", zorder=4)

    bg.text(1864, 1022, "NVDA  $162.82  (-33.0%)", color=CORAL_RED, fontsize=14.5, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.40,rounding_size=0.45", fc=ROSE_SOFT, ec=CORAL_RED, lw=1.4), zorder=4)

    bg.plot([56, 1864], [976, 976], color=GRID_LIGHT, lw=1.4, zorder=1)
    return fig, bg


def style_white_ax(ax, grid_axis="both"):
    ax.set_facecolor(BG_SOFT)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color(BORDER_LIGHT)
        ax.spines[sp].set_linewidth(1.3)
    ax.grid(True, axis=grid_axis, color=GRID_LIGHT, linestyle="--", linewidth=0.9, alpha=0.9)
    ax.tick_params(labelsize=12, colors=INK_MUTED, pad=6)


def hex_to_rgba(hx: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), alpha)


def wrap_words_to_lines(words: List[str], font, max_width: int, draw: ImageDraw.ImageDraw) -> List[List[str]]:
    lines = []
    cur = []
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur.append(w)
        else:
            lines.append(cur)
            cur = [w]
    if cur:
        lines.append(cur)
    return lines[:2]


def composite_caption_and_progress(rgb: np.ndarray, beat: CaptionBeat, beat_progress: float,
                                   global_progress: float) -> np.ndarray:
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", (W_PX, H_PX), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    d.rectangle([0, 0, int(W_PX * global_progress), 6], fill=hex_to_rgba(beat.accent, 255))

    pill_w = 1480
    pill_h = 104
    px0 = (W_PX - pill_w) // 2
    py0 = H_PX - 130
    px1 = px0 + pill_w
    py1 = py0 + pill_h

    d.rounded_rectangle([px0 + 4, py0 + 6, px1 + 4, py1 + 6], radius=24, fill=(15, 23, 42, 45))
    d.rounded_rectangle([px0, py0, px1, py1], radius=24, fill=(15, 23, 42, 238),
                        outline=hex_to_rgba(beat.accent, 230), width=3)

    prog_w = max(24, int((pill_w - 40) * max(0.0, min(1.0, beat_progress))))
    d.rounded_rectangle([px0 + 20, py1 - 9, px0 + 20 + prog_w, py1 - 4], radius=3,
                        fill=hex_to_rgba(beat.accent, 255))

    em_size = 64
    em_img = get_emoji_rgba(beat.emoji, size=em_size)
    overlay.alpha_composite(em_img, (px0 + 24, py0 + (pill_h - em_size) // 2 - 2))

    font = load_pil_font(28, bold=True)
    text_x_start = px0 + 108
    max_text_w = pill_w - 138
    words = beat.caption.split()
    lines = wrap_words_to_lines(words, font, max_text_w, d)

    total_words = sum(len(ln) for ln in lines)
    spoken_idx = int(beat_progress * (total_words + 0.5))

    hl_tokens = [h.lower() for h in beat.highlights]
    acc_rgba = hex_to_rgba(beat.accent, 255)
    line_h = 36
    total_txt_h = len(lines) * line_h
    start_y = py0 + (pill_h - 8 - total_txt_h) // 2

    word_counter = 0
    for li, ln_words in enumerate(lines):
        full_ln = " ".join(ln_words)
        ln_w = d.textbbox((0, 0), full_ln, font=font)[2]
        cur_x = text_x_start + max(0, (max_text_w - ln_w) // 2)
        cur_y = start_y + li * line_h

        for w in ln_words:
            clean_w = w.lower().strip(".,!?:;—-")
            is_hl = any(h in clean_w for h in hl_tokens)
            is_spoken = word_counter <= spoken_idx
            if is_hl:
                col = acc_rgba
            elif is_spoken:
                col = (255, 255, 255, 255)
            else:
                col = (180, 195, 215, 255)

            d.text((cur_x, cur_y), w, fill=col, font=font)
            w_adv = d.textbbox((0, 0), w + " ", font=font)[2]
            cur_x += w_adv
            word_counter += 1

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out)


# ==============================================================================
# 5. THE 14 VISUAL-FIRST ANIMATED SCENES (ZERO POWERPOINT SLIDES!)
# ==============================================================================
def render_scene_01(data, t, s_idx, n_sc):
    """01. THE $1.95T CLIFF DIVE (30-Day Color-Shifting Plunge + Wipeout Counter)"""
    fig, bg = create_white_stage(s_idx, n_sc, "SHOCKWAVE", "$1.95 TRILLION WIPED OUT IN 30 DAYS", CORAL_RED, t)
    p = ease_out_cubic(min(1.0, t * 1.15))
    prices = data["p_intra"]
    n_show = max(15, int(len(prices) * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = np.arange(n_show)
    y = prices[:n_show]

    ax.plot(x[:min(n_show, 3510)], y[:min(n_show, 3510)], color=EMERALD, lw=3.0, zorder=4)
    ax.fill_between(x[:min(n_show, 3510)], 148, y[:min(n_show, 3510)], color=EMERALD, alpha=0.14, zorder=2)

    if n_show > 3510:
        s1 = slice(3509, min(n_show, 4680))
        ax.plot(x[s1], y[s1], color=AMBER_GOLD, lw=3.2, zorder=4)
        ax.fill_between(x[s1], 148, y[s1], color=AMBER_GOLD, alpha=0.18, zorder=2)
    if n_show > 4680:
        s2 = slice(4679, n_show)
        ax.plot(x[s2], y[s2], color=CORAL_RED, lw=3.5, zorder=5)
        ax.fill_between(x[s2], 148, y[s2], color=CORAL_RED, alpha=0.22, zorder=2)

    ax.scatter([x[-1]], [y[-1]], color=INK_DARK, s=110, zorder=6)
    ax.scatter([x[-1]], [y[-1]], color=CORAL_RED if y[-1] < 200 else EMERALD, s=380, alpha=0.28, zorder=5)

    if n_show > 205:
        ax.scatter([203], [242.95], color=EMERALD, s=90, zorder=6)
        ax.annotate("Oct 6 Peak: $242.95 ($5.90T)", (203, 242.95), xytext=(480, 245.5),
                    fontsize=13.5, fontweight="bold", color=EMERALD,
                    arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.32", fc=BG_WHITE, ec=EMERALD, lw=1.6), zorder=7)
        stamp_emoji_on_ax(ax, "🔥", 360, 245.5, size=54, zoom=0.68, zorder=8)

    if n_show > 5460:
        ax.scatter([5460], [153.41], color=CORAL_RED, s=110, zorder=6)
        ax.annotate("Nov 12 Bottom Tick: $153.41", (5460, 153.41), xytext=(3950, 153.8),
                    fontsize=13.5, fontweight="bold", color=CORAL_RED,
                    arrowprops=dict(arrowstyle="->", color=CORAL_RED, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.32", fc=BG_WHITE, ec=CORAL_RED, lw=1.6), zorder=7)
        stamp_emoji_on_ax(ax, "😱", 3800, 154.0, size=54, zoom=0.68, zorder=8)

    cur_mcap = y[-1] * 24.285 / 1000.0
    lost_t = max(0.0, 5.90 - cur_mcap)
    ax.text(5680, 238, f"MARKET CAP ERASED\n${cur_mcap:.2f}T  (-${lost_t:.2f}T)\n{(y[-1]/242.95 - 1)*100:+.1f}% FROM PEAK",
            fontsize=24, fontweight="bold", color=CORAL_RED, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.48", fc=BG_WHITE, ec=CORAL_RED, lw=2.2), zorder=8)

    d30 = data["df_d30"]
    xticks = [i * 195 for i in range(0, len(d30), 5)]
    ax.set_xticks(xticks)
    ax.set_xticklabels([d30["date_str"].iloc[i] for i in range(0, len(d30), 5)], fontsize=12.5, fontweight="bold")
    ax.set_xlim(-80, 5980)
    ax.set_ylim(148, 255)
    ax.set_ylabel("Share Price ($)", fontsize=13.5, fontweight="bold")
    return fig


def render_scene_02(data, t, s_idx, n_sc):
    """02. 3-YEAR ROCKET + UNDERWATER DRAWDOWN + $10K BAG RACE"""
    fig, bg = create_white_stage(s_idx, n_sc, "BIG PICTURE", "3-YEAR ROCKET VS. THE $10,000 FOMO TEST", COBALT_BLUE, t)
    df = data["df_3y"]
    p = ease_out_cubic(min(1.0, t * 1.15))
    n_show = max(8, int(len(df) * p))

    ax1 = fig.add_axes([0.055, 0.385, 0.57, 0.475], facecolor=BG_SOFT)
    style_white_ax(ax1)
    x = df["day"].iloc[:n_show].values
    y = df["close"].iloc[:n_show].values
    ax1.plot(x, y, color=COBALT_BLUE, lw=3.0, zorder=4)
    ax1.fill_between(x, 40, y, color=COBALT_BLUE, alpha=0.12, zorder=2)
    ax1.scatter([x[-1]], [y[-1]], color=INK_DARK, s=80, zorder=5)

    for dx, dy, txt, ofs, col in [
        (0, 50.08, "$49.97 Start", (18, 25), COBALT_BLUE),
        (323, 97.41, "DeepSeek Dip", (-35, -36), AMBER_GOLD),
        (696, 240.18, "ATH $242.95", (-105, 8), EMERALD),
    ]:
        if n_show > dx + 2:
            ax1.scatter([dx], [dy], color=col, s=75, zorder=6)
            ax1.annotate(txt, (dx, dy), xytext=ofs, textcoords="offset points",
                         fontsize=11.5, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
                         bbox=dict(boxstyle="round,pad=0.25", fc=BG_WHITE, ec=col, lw=1.3), zorder=7)
    ax1.set_xlim(-15, 745)
    ax1.set_ylim(38, 268)
    ax1.set_xticks([])
    ax1.set_ylabel("Price ($)", fontsize=12.5, fontweight="bold")
    ax1.set_title("3-Year AI Supercycle (+225% Net)", fontsize=15, fontweight="bold", color=INK_DARK, loc="left", pad=8)

    ax_dd = fig.add_axes([0.055, 0.185, 0.57, 0.165], facecolor=BG_SOFT)
    style_white_ax(ax_dd)
    dd = df["close_dd_pct"].iloc[:n_show].values
    ax_dd.plot(x, dd, color=CORAL_RED, lw=2.0)
    ax_dd.fill_between(x, 0, dd, color=CORAL_RED, alpha=0.25)
    ax_dd.set_xlim(-15, 745)
    ax_dd.set_ylim(-44, 3)
    ax_dd.set_xticks([0, 250, 500, 725])
    ax_dd.set_xticklabels(["Dec '23", "Dec '24", "Dec '25", "Nov '26"], fontsize=11.5, fontweight="bold")
    ax_dd.set_ylabel("DD %", fontsize=11.5, fontweight="bold")

    ax2 = fig.add_axes([0.675, 0.185, 0.275, 0.675], facecolor=BG_SOFT)
    style_white_ax(ax2, grid_axis="y")
    val_early = 10000.0 + p * (32584.0 - 10000.0)
    val_peak = 10000.0 + p * (48619.0 - 10000.0)
    val_late = 10000.0 - p * (10000.0 - 6702.0)

    bars = ax2.bar(["Dec '23\nPeak", "Dec '23\nTODAY", "Oct 6\nFOMO"], [val_peak, val_early, val_late],
                   width=0.55, color=[VIOLET_QUANT, EMERALD, CORAL_RED], zorder=3)
    ax2.axhline(10000, color=INK_MUTED, ls="--", lw=1.6, zorder=4)
    ax2.text(1.48, 11200, "$10K Start", color=INK_MUTED, fontsize=11, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc=BG_WHITE, ec="none", alpha=0.85), zorder=5)
    for b, v, em in zip(bars, [val_peak, val_early, val_late], ["🚀", "💰", "😱"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1400, f"${v:,.0f}",
                 ha="center", fontsize=14.5, fontweight="bold", color=INK_DARK)
        if p > 0.65:
            stamp_emoji_on_ax(ax2, em, b.get_x() + b.get_width() / 2, v + 5200, size=50, zoom=0.65, zorder=7)
    ax2.set_ylim(0, 58000)
    ax2.set_title("$10,000 Bag Race", fontsize=16, fontweight="bold", color=INK_DARK, pad=10)
    ax2.tick_params(axis="x", labelsize=12)
    return fig


def render_scene_03(data, t, s_idx, n_sc):
    """03. CAMERA ZOOM: 30-DAY CANDLES + VOLATILITY BARCODE EXPLOSION"""
    fig, bg = create_white_stage(s_idx, n_sc, "REGIME SHIFT", "CHILL DRIFT VS. 82% VOLATILITY EXPLOSION", AMBER_GOLD, t)
    d30 = data["df_d30"]
    p = ease_out_cubic(min(1.0, t * 1.2))
    n_show = max(3, int(len(d30) * p))

    ax1 = fig.add_axes([0.055, 0.390, 0.89, 0.475], facecolor=BG_WHITE)
    style_white_ax(ax1)
    ax1.axvspan(-0.5, 17.5, color=SKY_SOFT, alpha=0.55, zorder=1)
    ax1.axvspan(17.5, 29.5, color=ROSE_SOFT, alpha=0.55, zorder=1)
    ax1.axvline(17.5, color=AMBER_GOLD, ls="--", lw=2.2, zorder=2)

    ax1.text(8.5, 248.5, "CALM REGIME  •  21.4% VOL", color=COBALT_BLUE, fontsize=13.5, fontweight="bold", ha="center")
    if n_show > 19:
        ax1.text(23.5, 248.5, "CHAOS REGIME  •  43.3% AVG VOL", color=CORAL_RED, fontsize=13.5, fontweight="bold", ha="center")

    for i in range(n_show):
        r = d30.iloc[i]
        col = EMERALD if r["close"] >= r["open"] else CORAL_RED
        ax1.plot([i, i], [r["low"], r["high"]], color=col, lw=2.4, zorder=3)
        bot = min(r["open"], r["close"])
        bh = max(0.55, abs(r["close"] - r["open"]))
        ax1.add_patch(patches.Rectangle((i - 0.33, bot), 0.66, bh, facecolor=col, edgecolor=col, zorder=4))

    if n_show > 19:
        ax1.add_patch(Circle((18, 213.72), 1.0, fill=False, ec=AMBER_GOLD, lw=2.5, zorder=6))
        ax1.annotate("Oct 29 Leak", (18, 214.5), xytext=(14.0, 198),
                     fontsize=12, fontweight="bold", color=AMBER_GOLD,
                     arrowprops=dict(arrowstyle="->", color=AMBER_GOLD, lw=1.6),
                     bbox=dict(boxstyle="round,pad=0.25", fc=BG_WHITE, ec=AMBER_GOLD))
    if n_show > 28:
        stamp_emoji_on_ax(ax1, "⚡", 28, 174, size=54, zoom=0.72, zorder=8)

    ax1.set_xlim(-0.8, 29.8)
    ax1.set_ylim(147, 255)
    ax1.set_xticks([])
    ax1.set_ylabel("Price ($)", fontsize=13, fontweight="bold")

    ax2 = fig.add_axes([0.055, 0.185, 0.89, 0.175], facecolor=BG_SOFT)
    style_white_ax(ax2, grid_axis="y")
    rvols = d30["rvol"].iloc[:n_show].values
    cols = [COBALT_BLUE if i < 18 else (CORAL_RED if v > 40 else AMBER_GOLD) for i, v in enumerate(rvols)]
    ax2.bar(np.arange(n_show), rvols, color=cols, width=0.68, zorder=3)
    ax2.axhline(21.4, color=COBALT_BLUE, ls=":", lw=1.4)
    if n_show > 23:
        ax2.text(23, 66.5, "63.6%", ha="center", fontsize=11.5, fontweight="bold", color=CORAL_RED)
    if n_show > 28:
        ax2.text(28, 84.5, "82.3% MAX!", ha="center", fontsize=12, fontweight="bold", color=CORAL_RED)
    ax2.set_xlim(-0.8, 29.8)
    ax2.set_ylim(0, 98)
    ax2.set_xticks(range(0, 30, 3))
    ax2.set_xticklabels([d30["date_str"].iloc[i] for i in range(0, 30, 3)], fontsize=12, fontweight="bold")
    ax2.set_ylabel("Vol %", fontsize=12, fontweight="bold")
    return fig


def render_scene_04(data, t, s_idx, n_sc):
    """04. INTRADAY ZOOM: NOV 3–11 WATERFALL & THE 4 SCANDAL DOMINOES"""
    fig, bg = create_white_stage(s_idx, n_sc, "DEEP ZOOM", "THE 4 DOMINOES THAT BROKE THE CHART (NOV 3–11)", CORAL_RED, t)
    df_z = data["df_crisis_zoom"]
    p = ease_out_cubic(min(1.0, t * 1.15))
    n_show = max(25, int(len(df_z) * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = np.arange(n_show)
    y = df_z["price"].iloc[:n_show].values

    dates_z = df_z["date"].values[:n_show]
    u_dates = sorted(df_z["date"].unique())
    for d_i, d_val in enumerate(u_dates):
        m = (dates_z == d_val)
        if not np.any(m):
            continue
        xi = x[m]
        yi = y[m]
        col = CORAL_RED if yi[-1] < yi[0] else EMERALD
        ax.plot(xi, yi, color=col, lw=2.6, zorder=4)
        ax.fill_between(xi, 162, yi, color=col, alpha=0.10, zorder=2)

    day_starts = {d: int(np.where(df_z["date"].values == d)[0][0]) for d in u_dates}
    domino_specs = []
    for d in u_dates:
        s_i = day_starts[d]
        if d.day == 5:
            domino_specs.append((s_i + 150, 183.5, "1. NOV 5: -$448B Semi Waterfall (-9.3%)", CORAL_RED, (-180, -35)))
        elif d.day == 6:
            domino_specs.append((s_i + 10, 194.5, "2. NOV 6: FT Spy Probe Story", AMBER_GOLD, (-20, 26)))
        elif d.day == 9:
            domino_specs.append((s_i, 172.79, "3. NOV 9: -7.4% Weekend Gap", CORAL_RED, (-10, -45)))
        elif d.day == 11:
            domino_specs.append((s_i + 185, 173.85, "4. NOV 11: 2nd Affair -> Emergency Board", VIOLET_QUANT, (-310, 42)))

    for idx_pt, py, txt, col, ofs in domino_specs:
        if n_show > idx_pt:
            ax.scatter([idx_pt], [py], color=col, s=130, zorder=6)
            ax.annotate(txt, (idx_pt, py), xytext=ofs, textcoords="offset points",
                        fontsize=12.5, fontweight="bold", color=col,
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.8),
                        bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=col, lw=1.6), zorder=7)

    xticks = [day_starts[d] for d in u_dates]
    ax.set_xticks(xticks)
    ax.set_xticklabels([d.strftime("%b %d") for d in u_dates], fontsize=12, fontweight="bold")
    ax.set_xlim(-30, len(df_z) + 40)
    ax.set_ylim(162, 214)
    ax.set_ylabel("2-Min Intraday Price ($)", fontsize=13.5, fontweight="bold")
    return fig


def render_scene_05(data, t, s_idx, n_sc):
    """05. BLACK THURSDAY LIVE 2-MIN SQUEEZE REPLAY (NOV 12)"""
    fig, bg = create_white_stage(s_idx, n_sc, "LIVE REPLAY", "BLACK THURSDAY: $153.41 CRASH TO +8.8% SQUEEZE", EMERALD, t)
    thu = data["df_thu"]
    p = ease_out_cubic(min(1.0, t * 1.12))
    n_show = max(2, int(len(thu) * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    ax.axhline(173.85, color=INK_DIM, ls="--", lw=1.6, zorder=2)
    ax.text(3, 174.4, "Wed Nov 11 Close: $173.85", color=INK_MUTED, fontsize=12.5, fontweight="bold")
    ax.annotate("", xy=(0, 153.55), xytext=(0, 173.7),
                arrowprops=dict(arrowstyle="->", color=CORAL_RED, lw=3.2), zorder=5)
    ax.text(3.5, 169.0, "-11.8% GAP\n(Jensen Exits)", color=CORAL_RED, fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc=ROSE_SOFT, ec=CORAL_RED, lw=1.4), zorder=6)

    x = np.arange(n_show)
    y = thu["price"].iloc[:n_show].values
    ax.plot(x, y, color=EMERALD, lw=3.4, zorder=4)
    ax.fill_between(x, 150.5, y, color=EMERALD, alpha=0.16, zorder=2)

    ax.scatter([0], [153.41], color=CORAL_RED, s=140, zorder=6)
    ax.scatter([0], [153.41], color=CORAL_RED, s=550 * (0.6 + 0.4 * abs(math.sin(t * 8))), alpha=0.22, zorder=5)
    ax.annotate("9:30 AM: $153.41 BOTTOM TICK!", (0, 153.41), xytext=(16, 152.2),
                fontsize=12.5, fontweight="bold", color=CORAL_RED,
                arrowprops=dict(arrowstyle="->", color=CORAL_RED, lw=1.8),
                bbox=dict(boxstyle="round,pad=0.28", fc=BG_WHITE, ec=CORAL_RED, lw=1.5), zorder=7)

    if n_show > 14:
        ax.scatter([14], [162.66], color=COBALT_BLUE, s=95, zorder=6)
        ax.annotate("9:58 AM: +6.0% in 28 mins!", (14, 162.66), xytext=(22, 158.0),
                    fontsize=12, fontweight="bold", color=COBALT_BLUE,
                    arrowprops=dict(arrowstyle="->", color=COBALT_BLUE, lw=1.5),
                    bbox=dict(boxstyle="round,pad=0.25", fc=BG_WHITE, ec=COBALT_BLUE), zorder=7)

    if n_show > 50:
        ax.scatter([50], [166.87], color=AMBER_GOLD, s=120, zorder=6)
        ax.annotate("11:10 AM PEAK: $166.87 (+8.77%)", (50, 166.87), xytext=(68, 169.5),
                    fontsize=13, fontweight="bold", color=AMBER_GOLD,
                    arrowprops=dict(arrowstyle="->", color=AMBER_GOLD, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=AMBER_GOLD, lw=1.5), zorder=7)
        stamp_emoji_on_ax(ax, "🚀", 122, 169.8, size=56, zoom=0.70, zorder=8)

    cur_t = thu["dt_et"].iloc[n_show - 1].strftime("%I:%M %p ET")
    gain_pct = (y[-1] / 153.41 - 1.0) * 100.0
    ax.text(192, 173.0, f"CLOCK: {cur_t}\nFROM OPEN: {gain_pct:+.2f}%\nVOL: 747.7M SHS",
            fontsize=15.5, fontweight="bold", color=EMERALD, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.45", fc=BG_WHITE, ec=EMERALD, lw=2.0), zorder=8)

    ticks = [0, 30, 60, 90, 120, 150, 194]
    ax.set_xticks(ticks)
    ax.set_xticklabels([thu["dt_et"].iloc[i].strftime("%H:%M") for i in ticks], fontsize=12.5, fontweight="bold")
    ax.set_xlim(-6, 199)
    ax.set_ylim(150.5, 176.5)
    ax.set_ylabel("Nov 12 Price ($)", fontsize=13.5, fontweight="bold")
    return fig


def render_scene_06(data, t, s_idx, n_sc):
    """06. FRIDAY HIGHER LOW & THE $162.83 2-DAY TWAP MAGNET"""
    fig, bg = create_white_stage(s_idx, n_sc, "EQUILIBRIUM", "FRIDAY HIGHER LOW & EXACT $162.83 TWAP MAGNET", COBALT_BLUE, t)
    d2 = data["df_2day"]
    p = ease_out_cubic(min(1.0, t * 1.15))
    n_show = max(195, int(195 + (len(d2) - 195) * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = np.arange(n_show)
    y = d2["price"].iloc[:n_show].values
    tw = d2["twap"].iloc[:n_show].values

    ax.axvline(195, color=BORDER_LIGHT, lw=2.5, ls="--", zorder=2)
    ax.text(97, 168.8, "THU NOV 12", color=INK_MUTED, fontsize=13, fontweight="bold", ha="center")
    ax.text(292, 168.8, "FRI NOV 13", color=COBALT_BLUE, fontsize=13, fontweight="bold", ha="center")

    ax.plot(x, y, color=COBALT_BLUE, lw=2.8, label="2-Min Price", zorder=4)
    ax.plot(x, tw, color=AMBER_GOLD, lw=3.0, ls="--", label="2-Day Crisis TWAP ($162.83)", zorder=5)

    if n_show > 245:
        ax.plot([0, 242], [153.41, 158.52], color=EMERALD, lw=2.8, ls=":", zorder=5)
        ax.scatter([0, 242], [153.41, 158.52], color=EMERALD, s=110, zorder=6)
        ax.annotate("Higher Low: $158.52 (+3.3%)", (242, 158.52), xytext=(190, 154.0),
                    fontsize=13, fontweight="bold", color=EMERALD,
                    arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=EMERALD, lw=1.5), zorder=7)

    if n_show > 375:
        ax.scatter([389], [162.82], color=AMBER_GOLD, s=130, zorder=7)
        ax.annotate("PINNED TO 1¢!\nClose $162.82 vs TWAP $162.83", (389, 162.82), xytext=(285, 165.8),
                    fontsize=13, fontweight="bold", color=AMBER_GOLD,
                    arrowprops=dict(arrowstyle="->", color=AMBER_GOLD, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.32", fc=BG_WHITE, ec=AMBER_GOLD, lw=1.6), zorder=8)
        stamp_emoji_on_ax(ax, "🧲", 272, 166.7, size=54, zoom=0.72, zorder=9)

    ax.set_xticks([0, 97, 195, 292, 389])
    ax.set_xticklabels(["Thu 9:30", "Thu Mid", "Fri 9:30", "Fri Mid", "Fri Close"], fontsize=12.5, fontweight="bold")
    ax.set_xlim(-6, 398)
    ax.set_ylim(152, 170)
    ax.set_ylabel("Price ($)", fontsize=13.5, fontweight="bold")
    ax.legend(loc="lower right", facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, fontsize=12.5)
    return fig


def render_scene_07(data, t, s_idx, n_sc):
    """07. INTRADAY CHAOS CLOCK: WHEN DOES NVDA MOVE FASTEST?"""
    fig, bg = create_white_stage(s_idx, n_sc, "TIME ANALYTICS", "INTRADAY CHAOS CLOCK: OPENING 30 MINS = 3.8X", AMBER_GOLD, t)
    smile = data["smile"]
    p = ease_out_cubic(min(1.0, t * 1.2))

    ax = fig.add_axes([0.06, 0.185, 0.885, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    b_idx = smile.index.values
    pre_v = smile["Pre-Crisis"].values * p
    cri_v = smile["Crisis"].values * p

    ax.axvspan(-0.2, 1.5, color=ROSE_SOFT, alpha=0.80, zorder=1)
    ax.axvspan(5.5, 9.5, color=SKY_SOFT, alpha=0.55, zorder=1)
    ax.text(0.65, 0.355, "OPENING\nCHAOS ZONE", color=CORAL_RED, fontsize=13.5, fontweight="bold", ha="center", va="top")
    ax.text(7.5, 0.355, "MIDDAY LULL\n(LOWEST SWINGS)", color=COBALT_BLUE, fontsize=13, fontweight="bold", ha="center", va="top")

    ax.plot(b_idx, cri_v, color=CORAL_RED, lw=3.8, marker="o", markersize=9, label="Crisis Regime (Oct 29–Nov 13)", zorder=5)
    ax.plot(b_idx, pre_v, color=COBALT_BLUE, lw=3.0, marker="s", markersize=7, label="Pre-Crisis (Oct 5–28)", zorder=4)
    ax.fill_between(b_idx, pre_v, cri_v, color=CORAL_RED, alpha=0.14, zorder=2)

    if p > 0.6:
        ax.annotate("0.325% per 2-min bar!\n3.8X more violent than midday", (0, cri_v[0]), xytext=(2.1, 0.285),
                    fontsize=13.5, fontweight="bold", color=CORAL_RED,
                    arrowprops=dict(arrowstyle="->", color=CORAL_RED, lw=2.0),
                    bbox=dict(boxstyle="round,pad=0.35", fc=BG_WHITE, ec=CORAL_RED, lw=1.6), zorder=7)
        stamp_emoji_on_ax(ax, "⏰", 1.9, 0.30, size=56, zoom=0.70, zorder=8)

    ax.set_xticks(range(13))
    labels = ["9:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:30"]
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.set_xlim(-0.4, 12.4)
    ax.set_ylim(0.02, 0.375)
    ax.set_ylabel("Avg Abs Move per 2-Min Bar (%)", fontsize=13.5, fontweight="bold")
    ax.legend(loc="upper right", facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, fontsize=13)
    return fig


def render_scene_08(data, t, s_idx, n_sc):
    """08. RUBBER BAND ANALYTICS: 200-SMA STRETCH & 2-SIGMA BOLLINGER ZOOM INSET"""
    fig, bg = create_white_stage(s_idx, n_sc, "QUANT FLOOR", "200-SMA RUBBER BAND (-20.3%) & EXACT 2σ BOUNCE", VIOLET_QUANT, t)
    df = data["df_3y"].iloc[-120:].copy().reset_index(drop=True)
    p = ease_out_cubic(min(1.0, t * 1.2))
    n_show = max(12, int(len(df) * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = np.arange(n_show)
    ax.fill_between(x, df["bb_lower"].iloc[:n_show], df["bb_upper"].iloc[:n_show],
                    color=VIOLET_QUANT, alpha=0.14, label="20-Day Bollinger Band (±2σ)")
    ax.plot(x, df["bb_lower"].iloc[:n_show], color=VIOLET_QUANT, ls=":", lw=2.2)
    ax.plot(x, df["bb_upper"].iloc[:n_show], color=VIOLET_QUANT, ls=":", lw=1.6)
    ax.plot(x, df["sma200"].iloc[:n_show], color=AMBER_GOLD, lw=3.0, label="200-Day SMA ($204.24)")
    ax.plot(x, df["close"].iloc[:n_show], color=INK_DARK, lw=2.8, label="Daily Close")

    if n_show > 118:
        ax.annotate("", xy=(119, 162.82), xytext=(119, 204.24),
                    arrowprops=dict(arrowstyle="<->", color=CORAL_RED, lw=3.0), zorder=6)
        ax.text(116.5, 183.5, "-20.3% Stretch\n(-$41.42 vs 200 SMA)", color=CORAL_RED, fontsize=12.5, fontweight="bold",
                ha="right", va="center", bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=CORAL_RED, lw=1.5), zorder=7)

    ax.set_xlim(-2, 125)
    ax.set_ylim(142, 256)
    ax.set_xlabel("Last 120 Trading Days (~6 Months)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Price ($)", fontsize=13.5, fontweight="bold")
    ax.legend(loc="upper left", facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, fontsize=12.5)

    if p > 0.55:
        ax_in = fig.add_axes([0.105, 0.24, 0.295, 0.34], facecolor=BG_WHITE)
        for sp in ax_in.spines.values():
            sp.set_color(EMERALD)
            sp.set_linewidth(2.6)
        sub_d = data["df_3y"].iloc[-12:].reset_index(drop=True)
        ax_in.plot(np.arange(12), sub_d["bb_lower"], color=VIOLET_QUANT, ls="--", lw=2.2)
        for k_i in range(12):
            lo_v = 153.41 if k_i == 10 else sub_d["low"].iloc[k_i]
            hi_v = 166.87 if k_i == 10 else sub_d["high"].iloc[k_i]
            c_col = EMERALD if (k_i == 10 or sub_d["close"].iloc[k_i] >= sub_d["open"].iloc[k_i]) else CORAL_RED
            ax_in.plot([k_i, k_i], [lo_v, hi_v], color=c_col, lw=2.6, zorder=4)
        ax_in.plot(np.arange(12), sub_d["close"], color=INK_DARK, lw=2.0, alpha=0.85, zorder=5)
        ax_in.scatter([10], [153.41], color=EMERALD, s=120, zorder=6)
        ax_in.annotate("Nov 12: $153.41\nLower 2σ BB: $153.57\n(16¢ Precision Bounce!)", (10, 153.41),
                       xytext=(0.5, 146.5), fontsize=10.5, fontweight="bold", color=EMERALD,
                       arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.6))
        ax_in.text(0.55, 0.91, "ZOOM: 2σ BOLLINGER FLOOR", transform=ax_in.transAxes,
                   fontsize=11, fontweight="bold", color=EMERALD, ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.22", fc=MINT_SOFT, ec=EMERALD, lw=1.2))
        ax_in.set_xlim(-0.5, 11.8)
        ax_in.set_ylim(143, 204)
        ax_in.set_xticks([])
        stamp_emoji_on_ax(ax_in, "🎯", 1.2, 195, size=42, zoom=0.62, zorder=9)
    return fig


def render_scene_09(data, t, s_idx, n_sc):
    """09. 3-YEAR RSI HEATMAP (726 DAYS) + OVERSOLD ROCK-BOTTOM ZOOM"""
    fig, bg = create_white_stage(s_idx, n_sc, "MOMENTUM", "LOWEST RSI IN 3 FULL YEARS (22.68)", EMERALD, t)
    df = data["df_3y"]
    p = ease_out_cubic(min(1.0, t * 1.2))
    n_show = max(20, int(len(df) * p))

    ax = fig.add_axes([0.055, 0.185, 0.61, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = df["day"].iloc[14:n_show].values
    rsi = df["rsi14"].iloc[14:n_show].values
    ax.axhspan(0, 30, color=MINT_SOFT, alpha=0.85, zorder=1)
    ax.axhspan(70, 100, color=ROSE_SOFT, alpha=0.75, zorder=1)
    ax.axhline(30, color=EMERALD, ls="--", lw=1.8, zorder=2)
    ax.axhline(70, color=CORAL_RED, ls="--", lw=1.8, zorder=2)

    ax.plot(x, rsi, color=COBALT_BLUE, lw=2.3, zorder=4)
    os_mask = rsi < 30.0
    if np.any(os_mask):
        ax.scatter(x[os_mask], rsi[os_mask], color=EMERALD, s=45, zorder=5)

    ax.text(25, 86, "OVERBOUGHT (>70)", color=CORAL_RED, fontsize=12, fontweight="bold")
    ax.text(25, 11, "OVERSOLD BUY ZONE (<30)", color=EMERALD, fontsize=12, fontweight="bold")

    if n_show > 721:
        ax.scatter([721], [22.68], color=CORAL_RED, s=140, zorder=6)
        ax.annotate("3-YEAR LOW: 22.68", (721, 22.68), xytext=(540, 12),
                    fontsize=12.5, fontweight="bold", color=CORAL_RED,
                    arrowprops=dict(arrowstyle="->", color=CORAL_RED, lw=1.8),
                    bbox=dict(boxstyle="round,pad=0.28", fc=BG_WHITE, ec=CORAL_RED, lw=1.5), zorder=7)

    ax.set_xlim(0, 742)
    ax.set_ylim(5, 95)
    ax.set_xticks([0, 250, 500, 725])
    ax.set_xticklabels(["Dec '23", "Dec '24", "Dec '25", "Nov '26"], fontsize=12, fontweight="bold")
    ax.set_ylabel("14-Day Wilder RSI", fontsize=13.5, fontweight="bold")

    ax2 = fig.add_axes([0.705, 0.185, 0.24, 0.680], facecolor=BG_WHITE)
    style_white_ax(ax2)
    sub_r = df["rsi14"].iloc[-35:].values
    ax2.axhspan(0, 30, color=MINT_SOFT, alpha=0.90)
    ax2.axhline(30, color=EMERALD, ls="--", lw=1.8)
    n_sub = max(2, int(len(sub_r) * p))
    ax2.plot(np.arange(n_sub), sub_r[:n_sub], color=COBALT_BLUE, lw=3.2, zorder=4)
    if n_sub >= 31:
        ax2.scatter([30], [22.68], color=CORAL_RED, s=130, zorder=6)
        ax2.text(29, 17.5, "22.68 MIN", color=CORAL_RED, fontsize=12.5, fontweight="bold", ha="right")
    ax2.set_xlim(-1, 35)
    ax2.set_ylim(10, 75)
    ax2.set_xticks([0, 17, 34])
    ax2.set_xticklabels(["-35d", "-17d", "Now"], fontsize=11.5, fontweight="bold")
    ax2.set_title("ZOOM: NOVEMBER FLUSH", fontsize=14, fontweight="bold", color=INK_DARK, pad=8)
    stamp_emoji_on_ax(ax2, "💎", 26, 62, size=54, zoom=0.72, zorder=8)
    return fig


def render_scene_10(data, t, s_idx, n_sc):
    """10. TRADINGVIEW-STYLE MARKET PROFILE OVERLAY & LIQUIDITY AIR POCKETS"""
    fig, bg = create_white_stage(s_idx, n_sc, "ORDER FLOW", "MARKET PROFILE: $217.50 WALL & AIR-POCKET VOIDS", VIOLET_QUANT, t)
    prices = data["p_intra"]
    mids = data["profile_mids"]
    counts = data["profile_counts"]
    p = ease_out_cubic(min(1.0, t * 1.2))

    ax1 = fig.add_axes([0.055, 0.185, 0.525, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax1)
    ax1.plot(np.arange(len(prices)), prices, color=COBALT_BLUE, lw=2.2, zorder=4)

    for y_void, lbl_v in [(170.5, "AIR POCKET $170.50 (10m)"), (190.5, "AIR POCKET $190.50 (8m)"), (199.5, "AIR POCKET $199.50 (2m)")]:
        ax1.axhspan(y_void - 1.2, y_void + 1.2, color=ROSE_SOFT, alpha=0.80, zorder=1)
        ax1.text(120, y_void, lbl_v, color=CORAL_RED, fontsize=11, fontweight="bold", va="center", zorder=5)

    ax1.axhline(217.50, color=AMBER_GOLD, ls="--", lw=2.2, zorder=5)
    ax1.axhline(164.50, color=EMERALD, ls="--", lw=2.4, zorder=5)
    ax1.text(120, 219.5, "POC WALL: $217.50", color=AMBER_GOLD, fontsize=12.5, fontweight="bold")
    ax1.text(120, 165.8, "VAL DOOR: $164.50 (RE-ENTRY TRIGGER)", color=EMERALD, fontsize=12.5, fontweight="bold")
    ax1.set_xlim(0, 5850)
    ax1.set_ylim(150, 246)
    ax1.set_xticks([0, 1950, 3900, 5450])
    ax1.set_xticklabels(["Oct 5", "Oct 19", "Nov 2", "Nov 12"], fontsize=12, fontweight="bold")
    ax1.set_ylabel("Price ($)", fontsize=13.5, fontweight="bold")

    ax2 = fig.add_axes([0.610, 0.185, 0.335, 0.680], facecolor=BG_WHITE)
    style_white_ax(ax2, grid_axis="x")
    mask = (mids >= 152) & (mids <= 244)
    m_sub = mids[mask]
    c_sub = counts[mask] * p

    cols = []
    for m, c in zip(m_sub, counts[mask]):
        if abs(m - 217.5) < 0.6:
            cols.append(AMBER_GOLD)
        elif 164.0 <= m <= 240.0:
            cols.append(COBALT_BLUE if c >= 45 else "#93C5FD")
        else:
            cols.append(CORAL_RED)

    ax2.barh(m_sub, c_sub, height=0.82, color=cols, zorder=3)
    ax2.axhline(217.50, color=AMBER_GOLD, ls="--", lw=2.2, zorder=5)
    ax2.axhline(164.50, color=EMERALD, ls="--", lw=2.4, zorder=5)
    ax2.axhline(162.82, color=INK_DARK, ls="-", lw=2.0, zorder=6)

    if p > 0.6:
        ax2.text(560, 221.5, "18.6 HRS HERE", color=AMBER_GOLD, fontsize=12, fontweight="bold", ha="right")
        ax2.text(560, 157.5, "NOW: $162.82", color=INK_DARK, fontsize=12, fontweight="bold", ha="right")
        stamp_emoji_on_ax(ax2, "💎", 480, 171, size=48, zoom=0.68, zorder=8)

    ax2.set_xlim(0, 600)
    ax2.set_ylim(150, 246)
    ax2.set_yticks([])
    ax2.set_xlabel("Time at Price (2-Min Bars)", fontsize=12.5, fontweight="bold")
    return fig


def render_scene_11(data, t, s_idx, n_sc):
    """11. HISTORICAL CRASH DNA: NORMALIZED 45-DAY RECOVERIES AFTER >20% DROPS"""
    fig, bg = create_white_stage(s_idx, n_sc, "CRASH DNA", "EVERY PRIOR >20% CRASH BOUNCED +27% TO +66%", EMERALD, t)
    paths = data["recovery_paths"]
    p = ease_out_cubic(min(1.0, t * 1.18))
    n_step = max(2, int(46 * p))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x = np.arange(n_step)
    all_curves = np.array([c for _, c, _ in paths])
    min_c = all_curves.min(axis=0)[:n_step]
    max_c = all_curves.max(axis=0)[:n_step]
    ax.fill_between(x, min_c, max_c, color=MINT_SOFT, alpha=0.80, zorder=1, label="Historical 45-Day Recovery Zone")
    ax.axhline(0, color=INK_MUTED, ls="--", lw=1.4, zorder=2)

    for lbl, curve, col in paths:
        ax.plot(x, curve[:n_step], color=col, lw=3.2, label=lbl, zorder=4)
        if n_step > 43:
            ax.scatter([45], [curve[45]], color=col, s=80, zorder=5)
            y_adj = curve[45] + (1.6 if "Aug" in lbl else (-1.6 if "Spr" in lbl else 0.0))
            ax.text(45.6, y_adj, f"{curve[45]:+.1f}%", color=col, fontsize=12.5, fontweight="bold", va="center")

    ax.scatter([0], [0], color=CORAL_RED, s=160, zorder=7)
    ax.text(0.8, -4.5, "NOW (Nov 12 Trough = 0%)", color=CORAL_RED, fontsize=13, fontweight="bold")
    if p > 0.55:
        proj_x = np.linspace(0, 45, 20)
        proj_y = np.linspace(0, 40, 20)
        ax.plot(proj_x, proj_y, color=INK_DARK, ls="--", lw=2.8, zorder=6)
        ax.text(28, 43, "IF HISTORY REPEATS?\n(Twist: No Jensen this time)", color=INK_DARK, fontsize=13, fontweight="bold",
                ha="center", bbox=dict(boxstyle="round,pad=0.35", fc=AMBER_SOFT, ec=AMBER_GOLD, lw=1.8), zorder=8)
        stamp_emoji_on_ax(ax, "🧬", 4.0, 56, size=56, zoom=0.72, zorder=9)

    ax.set_xlim(-1, 51)
    ax.set_ylim(-10, 74)
    ax.set_xlabel("Trading Days After Crash Trough (Day 0 -> +45 Days)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Forward Gain From Trough (%)", fontsize=13.5, fontweight="bold")
    ax.legend(loc="upper left", facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, fontsize=12)
    return fig


def render_scene_12(data, t, s_idx, n_sc):
    """12. TUESDAY $108.9B EARNINGS BAR & JENSEN COMEBACK TUG-OF-WAR"""
    fig, bg = create_white_stage(s_idx, n_sc, "CATALYST", "TUE 4:20 PM: $108.9B BAR VS. COMEBACK WILDCARD", COBALT_BLUE, t)
    p = ease_out_cubic(min(1.0, t * 1.25))

    ax1 = fig.add_axes([0.055, 0.185, 0.45, 0.670], facecolor=BG_SOFT)
    style_white_ax(ax1, grid_axis="y")
    q_lbls = ["Q3 FY26\nActual", "Q2 FY27\nActual", "Q3 FY27\nGuide", "Q3 FY27\nStreet", "Q4 FY27\nNext Est"]
    q_vals = np.array([57.0, 96.2, 108.0, 108.9, 124.8]) * p
    q_cols = [INK_DIM, COBALT_BLUE, AMBER_GOLD, EMERALD, VIOLET_QUANT]
    bars = ax1.bar(q_lbls, q_vals, color=q_cols, width=0.56, zorder=3)
    for b, v in zip(bars, q_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"${v:.1f}B", ha="center", fontsize=13, fontweight="bold", color=INK_DARK)
    if p > 0.65:
        ax1.text(1.5, 134, "+91% YoY  •  EPS Est: $2.47\nMargin Watch: 74% -> 71-72% Q4",
                 ha="center", fontsize=12.5, fontweight="bold", color=EMERALD,
                 bbox=dict(boxstyle="round,pad=0.35", fc=BG_WHITE, ec=EMERALD, lw=1.6))
    ax1.set_ylim(0, 152)
    ax1.set_title("Quarterly Revenue Hypergrowth ($B)", fontsize=15.5, fontweight="bold", color=INK_DARK, pad=10)
    ax1.tick_params(axis="x", labelsize=11.5)

    ax2 = fig.add_axes([0.535, 0.185, 0.41, 0.670], facecolor=BG_WHITE)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")

    ax2.text(50, 94, "WEEKEND CATALYST TUG-OF-WAR", color=INK_DARK, fontsize=16, fontweight="bold", ha="center")
    split = 50 + 8 * math.sin(p * math.pi * 1.5)
    ax2.add_patch(FancyBboxPatch((4, 78), split - 4, 10, boxstyle="round,pad=0.2,rounding_size=2", fc=EMERALD, ec="none"))
    ax2.add_patch(FancyBboxPatch((split, 78), 96 - split, 10, boxstyle="round,pad=0.2,rounding_size=2", fc=CORAL_RED, ec="none"))
    ax2.text(8, 83, "BULL POWER", color=BG_WHITE, fontsize=12, fontweight="bold", va="center")
    ax2.text(92, 83, "BEAR RISK", color=BG_WHITE, fontsize=12, fontweight="bold", ha="right", va="center")

    ax2.add_patch(FancyBboxPatch((4, 42), 92, 30, boxstyle="round,pad=0.3,rounding_size=3", fc=MINT_SOFT, ec=EMERALD, lw=2.0))
    ax2.text(18, 63, "150,000+ 'STAND WITH JENSEN' PETITION", color=EMERALD, fontsize=13.5, fontweight="bold")
    ax2.text(18, 53, "Backed by Elon Musk  •  FT Scoop: Comeback talks!", color=INK_DARK, fontsize=13, fontweight="bold")
    stamp_emoji_on_ax(ax2, "🚀", 10, 57, size=56, zoom=0.72, zorder=8)

    ax2.add_patch(FancyBboxPatch((4, 6), 92, 30, boxstyle="round,pad=0.3,rounding_size=3", fc=ROSE_SOFT, ec=CORAL_RED, lw=2.0))
    ax2.text(18, 27, "8+ STREET DOWNGRADES & HOUSE PROBE", color=CORAL_RED, fontsize=13.5, fontweight="bold")
    ax2.text(18, 17, "HSBC $375 -> $170  •  Nov 18 Congress China Briefing", color=INK_DARK, fontsize=13, fontweight="bold")
    stamp_emoji_on_ax(ax2, "🏛️", 10, 21, size=56, zoom=0.72, zorder=8)
    return fig


def render_scene_13(data, t, s_idx, n_sc):
    """13. PROJECTIONS: MONTE CARLO FAN, ±9.5% OPTIONS CONE & 3 POST-EARNINGS PATHS"""
    fig, bg = create_white_stage(s_idx, n_sc, "PROJECTIONS", "POST-EARNINGS PROJECTIONS: ±9.5% CONE & 3 PATHS", VIOLET_QUANT, t)
    p = ease_out_cubic(min(1.0, t * 1.15))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    fri = data["df_fri"]["price"].values[-75:]
    x_hist = np.linspace(-30, 0, len(fri))
    ax.plot(x_hist, fri, color=COBALT_BLUE, lw=3.0, label="Fri Nov 13 Close Tape ($162.82)", zorder=5)
    ax.axvline(0, color=INK_DARK, ls="--", lw=2.0, zorder=3)
    ax.text(0.5, 198, "TUE 4:20 PM ET EARNINGS", color=INK_DARK, fontsize=12.5, fontweight="bold")

    mc = data["mc_paths"]
    n_fwd = max(2, int(mc.shape[1] * p))
    x_fwd = np.arange(n_fwd)

    for i in range(mc.shape[0]):
        ax.plot(x_fwd, mc[i, :n_fwd], color=VIOLET_QUANT, alpha=0.14, lw=1.2, zorder=2)

    x_full = np.linspace(0, 36, n_fwd)
    imp_u = 162.82 + (178.29 - 162.82) * np.sqrt(x_full / 36.0)
    imp_l = 162.82 - (162.82 - 147.35) * np.sqrt(x_full / 36.0)
    nrm_u = 162.82 + (169.33 - 162.82) * np.sqrt(x_full / 36.0)
    nrm_l = 162.82 - (162.82 - 156.31) * np.sqrt(x_full / 36.0)

    ax.fill_between(x_full, imp_l, imp_u, color=AMBER_SOFT, alpha=0.65, zorder=1, label="Options Implied ±9.5% ($147.35–$178.29)")
    ax.fill_between(x_full, nrm_l, nrm_u, color=MINT_SOFT, alpha=0.70, zorder=1, label="8-Qtr Historical Avg (±4.0%)")
    ax.plot(x_full, imp_u, color=AMBER_GOLD, ls="--", lw=2.0, zorder=3)
    ax.plot(x_full, imp_l, color=AMBER_GOLD, ls="--", lw=2.0, zorder=3)

    path_bull = 162.82 + (192.0 - 162.82) * (x_full / 36.0) ** 0.72
    path_chop = 162.82 + 2.8 * np.sin(x_full * 0.45)
    path_bear = 162.82 - (162.82 - 132.0) * (x_full / 36.0) ** 0.80

    ax.plot(x_full, path_bull, color=EMERALD, lw=4.0, zorder=6)
    ax.plot(x_full, path_chop, color=INK_MUTED, lw=3.0, ls="-.", zorder=6)
    ax.plot(x_full, path_bear, color=CORAL_RED, lw=4.0, zorder=6)

    if p > 0.68:
        ax.scatter([36, 36, 36], [path_bull[-1], path_chop[-1], path_bear[-1]],
                   color=[EMERALD, INK_MUTED, CORAL_RED], s=110, zorder=7)
        ax.text(36.8, path_bull[-1], "PATH A: BEAT / COMEBACK\n$181.60 -> $196.82", color=EMERALD, fontsize=12.5, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=EMERALD, lw=1.6))
        ax.text(36.8, path_chop[-1], "PATH B: IN-LINE CHOP\n$158–$168 (IV Crush!)", color=INK_DARK, fontsize=12, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=BORDER_LIGHT, lw=1.4))
        ax.text(36.8, path_bear[-1], "PATH C: GUIDE CUT\n$145.22 -> $122.16", color=CORAL_RED, fontsize=12.5, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.3", fc=BG_WHITE, ec=CORAL_RED, lw=1.6))
        stamp_emoji_on_ax(ax, "🔮", 30.5, 195.5, size=56, zoom=0.72, zorder=9)

    ax.set_xticks([-30, -15, 0, 18, 36])
    ax.set_xticklabels(["Fri Mid", "Fri 4PM", "Tue 4:20 PM", "Wed Open", "Fri Nov 20"], fontsize=12, fontweight="bold")
    ax.set_xlim(-31, 51)
    ax.set_ylim(124, 204)
    ax.set_ylabel("Projected Price ($)", fontsize=13.5, fontweight="bold")
    ax.legend(loc="upper left", facecolor=BG_WHITE, edgecolor=BORDER_LIGHT, fontsize=11.5)
    return fig


def render_scene_14(data, t, s_idx, n_sc):
    """14. VISUAL EXECUTION MAP: TRADINGVIEW LONG/SHORT ZONES + OPTIONS PAYOFF INSET"""
    fig, bg = create_white_stage(s_idx, n_sc, "GAME PLAN", "THE EXACT EXECUTION MAP: 3 NUMBERS TO WATCH", EMERALD, t)
    d2 = data["df_2day"]
    p = ease_out_cubic(min(1.0, t * 1.2))

    ax = fig.add_axes([0.055, 0.185, 0.89, 0.680], facecolor=BG_SOFT)
    style_white_ax(ax)

    x_h = np.arange(len(d2))
    ax.plot(x_h, d2["price"].values, color=COBALT_BLUE, lw=2.6, zorder=4)

    if p > 0.15:
        w_box = 210 * min(1.0, p * 1.3)
        ax.add_patch(patches.Rectangle((395, 164.50), w_box, 181.60 - 164.50, facecolor=EMERALD, alpha=0.18, edgecolor=EMERALD, lw=2.0, zorder=3))
        ax.add_patch(patches.Rectangle((395, 156.80), w_box, 164.50 - 156.80, facecolor=CORAL_RED, alpha=0.14, edgecolor=CORAL_RED, lw=1.4, zorder=3))
        ax.add_patch(patches.Rectangle((395, 140.00), w_box, 153.00 - 140.00, facecolor=CORAL_RED, alpha=0.20, edgecolor=CORAL_RED, lw=2.0, zorder=3))

    ax.axhline(168.28, color=AMBER_GOLD, ls="--", lw=2.2, zorder=5)
    ax.axhline(164.50, color=EMERALD, ls="-", lw=2.6, zorder=5)
    ax.axhline(153.41, color=CORAL_RED, ls="-", lw=2.6, zorder=5)

    ax.text(205, 169.8, "3. FIB GATE: $168.28 (Targets -> $174.54 -> $181.60)", color=AMBER_GOLD, fontsize=12, fontweight="bold",
            ha="left", bbox=dict(boxstyle="round,pad=0.22", fc=BG_WHITE, ec=AMBER_GOLD, lw=1.2), zorder=6)
    ax.text(205, 165.4, "2. VAL DOOR: $164.50 (Long Breakout | Stop $156.80)", color=EMERALD, fontsize=12, fontweight="bold",
            ha="left", bbox=dict(boxstyle="round,pad=0.22", fc=BG_WHITE, ec=EMERALD, lw=1.2), zorder=6)
    ax.text(12, 150.5, "1. CRASH FLOOR: $153.41 (Short <$153 -> $145.22 / $140)", color=CORAL_RED, fontsize=12, fontweight="bold",
            ha="left", bbox=dict(boxstyle="round,pad=0.22", fc=BG_WHITE, ec=CORAL_RED, lw=1.2), zorder=6)

    if p > 0.65:
        ax.text(500, 173.5, "LONG 3.8:1 R/R\nTarget $181.60", color=EMERALD, fontsize=14, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_WHITE, ec=EMERALD, lw=1.8), zorder=7)
        ax.text(500, 146.5, "SHORT 2.8:1 R/R\nTarget $140.00", color=CORAL_RED, fontsize=14, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.35", fc=BG_WHITE, ec=CORAL_RED, lw=1.8), zorder=7)
        stamp_emoji_on_ax(ax, "🎯", 580, 181.5, size=56, zoom=0.72, zorder=9)

    ax.set_xlim(-8, 635)
    ax.set_ylim(137, 188)
    ax.set_xticks([0, 195, 390, 510, 610])
    ax.set_xticklabels(["Thu Open", "Fri Open", "Fri Close ($162.82)", "Mon/Tue Trigger", "Post-Earnings"], fontsize=12, fontweight="bold")
    ax.set_ylabel("Price ($)", fontsize=13.5, fontweight="bold")

    if p > 0.50:
        ax_opt = fig.add_axes([0.085, 0.675, 0.275, 0.175], facecolor=BG_WHITE)
        for sp in ax_opt.spines.values():
            sp.set_color(VIOLET_QUANT)
            sp.set_linewidth(1.8)
        sg = np.linspace(125, 205, 100)
        strangle = np.maximum(sg - 175, 0) + np.maximum(150 - sg, 0) - 9.8
        condor = 3.2 - np.maximum(135 - sg, 0) + np.maximum(125 - sg, 0) - np.maximum(sg - 195, 0) + np.maximum(sg - 205, 0)
        ax_opt.axhline(0, color=INK_DIM, lw=1.0)
        ax_opt.plot(sg, strangle, color=AMBER_GOLD, lw=2.2, label="WSB $175C/$150P")
        ax_opt.plot(sg, condor, color=VIOLET_QUANT, lw=2.2, label="IV-Crush Condor")
        ax_opt.set_xlim(126, 204)
        ax_opt.set_ylim(-11, 20)
        ax_opt.set_yticks([])
        ax_opt.tick_params(axis="x", labelsize=9.5)
        ax_opt.set_title("OPTIONS PAYOFF (NOV 20 EXP)", fontsize=10.5, fontweight="bold", color=VIOLET_QUANT, pad=4)
        ax_opt.legend(loc="upper center", fontsize=8.5, frameon=False, ncol=2)
    return fig


# ==============================================================================
# 6. 14-SCENE REGISTRY WITH SYNCED TTS BEATS & CAPTIONS
# ==============================================================================
SCENES = [
    ("01_cliff_dive", "Shockwave: $1.95T Wiped Out", render_scene_01, [
        CaptionBeat("😱",
                    "Thirty days ago, Nvidia was the biggest company on Earth at five point nine trillion dollars.",
                    "30 days ago, Nvidia hit $5.90T — the biggest company ever.",
                    ["$5.90T", "biggest"], CORAL_RED),
        CaptionBeat("📉",
                    "Then a board scandal wiped out nearly two trillion dollars in thirty days. Watch how it snapped.",
                    "Then $1.95 TRILLION vanished in 30 days. Watch how it snapped.",
                    ["$1.95", "TRILLION", "vanished"], CORAL_RED),
    ]),
    ("02_supercycle_bag_race", "3-Year Rocket & $10K Bag Race", render_scene_02, [
        CaptionBeat("🚀",
                    "First, zoom way out. Over three years, Nvidia still rocketed from fifty bucks to two forty-two.",
                    "Zoom out: 3-year run from $49.97 -> $242.95 peak (+386%).",
                    ["$49.97", "$242.95", "+386%"], COBALT_BLUE),
        CaptionBeat("💰",
                    "An early ten-K buyer is still up big at thirty-two grand. An October peak buyer? Down to six-point-seven K.",
                    "$10K Bag Race: Dec '23 buyer = $32,584 | Oct '26 FOMO buyer = $6,702",
                    ["$32,584", "$6,702", "FOMO"], EMERALD),
    ]),
    ("03_regime_vol_zoom", "30-Day Regime Shift & 82% Vol", render_scene_03, [
        CaptionBeat("⚡",
                    "Zoom into the last thirty days. For eighteen sessions, volatility drifted calmly near twenty-one percent.",
                    "Oct 5–28: Calm drift at 21.4% annualized volatility.",
                    ["Calm", "21.4%"], COBALT_BLUE),
        CaptionBeat("🔥",
                    "Once October twenty-ninth leaked, daily volatility exploded four X, peaking at eighty-two percent!",
                    "Oct 29 onward: Volatility exploded 4X -> peaking at 82.3%!",
                    ["4X", "82.3%"], CORAL_RED),
    ]),
    ("04_scandal_dominoes", "Intraday Zoom: The 4 Crash Dominoes", render_scene_04, [
        CaptionBeat("📉",
                    "Zoom into the two-minute tape. November fifth triggered a four hundred forty-eight billion dollar waterfall.",
                    "Nov 5: -$448B single-day waterfall (-9.3% close-to-close).",
                    ["-$448B", "-9.3%"], CORAL_RED),
        CaptionBeat("⚠️",
                    "Then the China spy probe gapped it down seven percent, a second affair leaked, and the board pushed Jensen out.",
                    "Probe gap -7.4% -> 2nd affair leak -> Jensen exits after 33 yrs!",
                    ["-7.4%", "Jensen", "exits"], VIOLET_QUANT),
    ]),
    ("05_black_thursday_replay", "Black Thursday 2-Min Squeeze", render_scene_05, [
        CaptionBeat("😱",
                    "Thursday morning, Nvidia gapped down twelve percent straight to one fifty-three forty-one on the opening tick.",
                    "Nov 12 9:30 AM: Gapped -11.8% straight to $153.41 bottom tick!",
                    ["-11.8%", "$153.41", "bottom"], CORAL_RED),
        CaptionBeat("🚀",
                    "That exact tick was the bottom. In twenty-eight minutes it squeezed six percent, ripping up eight-point-eight percent!",
                    "Instant gamma squeeze: +6.0% in 28 mins -> +8.77% high ($166.87)!",
                    ["+6.0%", "+8.77%", "$166.87"], EMERALD),
    ]),
    ("06_friday_twap_magnet", "Friday Higher Low & TWAP Pin", render_scene_06, [
        CaptionBeat("📈",
                    "Friday tested the bounce. Sellers pushed down to one fifty-eight fifty-two — locking in a clean higher low.",
                    "Friday dip held $158.52 — a +3.3% Higher Low above Thursday.",
                    ["$158.52", "+3.3%", "Higher", "Low"], EMERALD),
        CaptionBeat("🧲",
                    "And look at the closing bell: one sixty-two eighty-two, pinned one cent from the two-day TWAP magnet.",
                    "Closed at $162.82 — pinned 1¢ away from the $162.83 2-Day TWAP magnet!",
                    ["1¢", "$162.82", "$162.83", "TWAP"], AMBER_GOLD),
    ]),
    ("07_intraday_chaos_clock", "Intraday 30-Min Chaos Clock", render_scene_07, [
        CaptionBeat("⏰",
                    "Here is an edge retail misses. We sliced nearly six thousand two-minute bars into thirty-minute buckets.",
                    "We sliced 5,850 2-min ticks into 30-min buckets to map danger.",
                    ["5,850", "30-min"], AMBER_GOLD),
        CaptionBeat("⚡",
                    "The opening half hour moves almost four times faster than midday. Stop getting chopped at lunch.",
                    "9:30–10:00 AM moves 3.8X faster than midday (0.325% / 2-min)!",
                    ["3.8X", "0.325%"], CORAL_RED),
    ]),
    ("08_rubber_band_bollinger", "200-SMA Stretch & 2σ Bounce", render_scene_08, [
        CaptionBeat("🎯",
                    "Zoom back out six months. Nvidia is stretched twenty percent below its two-hundred-day moving average.",
                    "Stretched -20.3% below 200-Day SMA ($204.24) — rare trend break.",
                    ["-20.3%", "200-Day", "$204.24"], VIOLET_QUANT),
        CaptionBeat("🎯",
                    "Look at the inset zoom: Thursday's crash bounced within sixteen cents of the two-sigma Bollinger floor.",
                    "Inset Zoom: $153.41 bounced 16¢ off the $153.57 2σ Bollinger floor!",
                    ["16¢", "$153.41", "$153.57", "2σ"], EMERALD),
    ]),
    ("09_rsi_extreme_heatmap", "3-Year RSI Rock Bottom (22.7)", render_scene_09, [
        CaptionBeat("💎",
                    "Across all seven hundred twenty-six trading days, Nvidia's daily RSI never got this washed out.",
                    "Across 726 days, daily RSI hit a 3-year rock bottom: 22.68!",
                    ["726", "22.68"], CORAL_RED),
        CaptionBeat("🚀",
                    "Every single time RSI dipped below thirty over the past three years, buyers stepped in with force.",
                    "Every prior <30 oversold dip triggered a sharp snap-back rally.",
                    ["<30", "oversold", "snap-back"], EMERALD),
    ]),
    ("10_market_profile_xray", "Market Profile & Air Pockets", render_scene_10, [
        CaptionBeat("💎",
                    "This Time Profile reveals where Wall Street actually traded. Heavy overhead supply sits at two seventeen fifty.",
                    "Time Profile X-Ray: Wall Street's biggest cluster sits at $217.50 POC.",
                    ["$217.50", "POC"], AMBER_GOLD),
        CaptionBeat("🚀",
                    "Right now price is knocking on one sixty-four fifty. Reclaim it, and hollow air pockets accelerate the bounce.",
                    "Cross the $164.50 VAL door -> fast slice through hollow air pockets!",
                    ["$164.50", "VAL", "air", "pockets"], EMERALD),
    ]),
    ("11_historical_crash_dna", "Prior >20% Crash Recovery DNA", render_scene_11, [
        CaptionBeat("🧬",
                    "We aligned all four prior twenty-percent-plus Nvidia crashes starting from their exact bottom tick.",
                    "All 4 prior >20% crashes aligned at Day 0 = Bottom Tick (0%).",
                    ["4", ">20%", "Day", "0"], COBALT_BLUE),
        CaptionBeat("🚀",
                    "Forty-five days later, every single crash rallied twenty-seven to sixty-six percent. The catch? Jensen led every one.",
                    "45 days later: ALL 4 rallied +27% to +66%. Twist: Jensen led them all.",
                    ["+27%", "+66%", "Jensen"], EMERALD),
    ]),
    ("12_catalyst_tug_of_war", "$108.9B Earnings vs. Wildcard", render_scene_12, [
        CaptionBeat("🏛️",
                    "Tuesday four twenty Eastern: interim CEO Colette Kress faces a massive one hundred nine billion dollar revenue bar.",
                    "Tue 4:20 PM ET: Q3 Est $108.9B (+91% YoY) | Margin watch: 74% -> 71%.",
                    ["$108.9B", "+91%", "74%"], COBALT_BLUE),
        CaptionBeat("🔥",
                    "Meanwhile, over one fifty thousand people signed to bring Jensen back, and reports say he is weighing a return.",
                    "Wildcard: 150K+ petition & FT comeback scoop vs. Nov 18 House probe!",
                    ["150K+", "comeback", "probe"], EMERALD),
    ]),
    ("13_projections_monte_carlo", "±9.5% Cone & 3 Projections", render_scene_13, [
        CaptionBeat("🔮",
                    "Options are pricing a wild nine-point-five percent swing after earnings — more than double Nvidia's normal four percent move.",
                    "Options price ±9.5% ($147.35–$178.29) — 2.4X normal earnings vol!",
                    ["±9.5%", "$147.35–$178.29", "2.4X"], AMBER_GOLD),
        CaptionBeat("🚀",
                    "Watch the three projected paths: a beat or comeback launches toward one ninety-six; a miss under one fifty-three flushes.",
                    "3 Paths: Beat $181–$196  |  IV Crush Chop  |  Miss $145–$122",
                    ["$181–$196", "Crush", "$145–$122"], VIOLET_QUANT),
    ]),
    ("14_trade_map_finale", "Visual Trade Map: 3 Key Levels", render_scene_14, [
        CaptionBeat("🎯",
                    "Here is the exact trade map. Bulls want above one sixty-four fifty, targeting one eighty-one, stopped at one fifty-six eighty.",
                    "LONG >$164.50 -> Targets $168.28 / $181.60 | Stop $156.80 (3.8:1 R/R)",
                    ["$164.50", "$181.60", "$156.80", "3.8:1"], EMERALD),
        CaptionBeat("🎯",
                    "Bears watch a crack under one fifty-three toward one forty. Bookmark these three numbers, and drop your play below!",
                    "SHORT <$153.00 -> $145.22 / $140 | Keys: $153.41, $164.50, $168.28",
                    ["$153.00", "$140", "$153.41", "$164.50", "$168.28"], CORAL_RED),
    ]),
]


# ==============================================================================
# 7. MACOS `say` TTS SYNTHESIZER & AUDIO MERGER
# ==============================================================================
def estimate_speech_seconds(text: str, rate_wpm: int = 195) -> float:
    words = max(1, len(text.split()))
    return max(2.8, (words / (rate_wpm / 60.0)) + 0.55)


def synthesize_tts_tracks(tmp_dir: str, voice: Optional[str], rate_wpm: int, use_tts: bool):
    say_bin = shutil.which("say")
    afconv_bin = shutil.which("afconvert")
    can_tts = use_tts and (say_bin is not None) and (afconv_bin is not None)

    if use_tts and not can_tts:
        print("[INFO] macOS `say`/`afconvert` not found on this OS — using calibrated timing (run on macOS for live TTS).")

    scene_timings = []
    for sc_slug, sc_title, _, beats in SCENES:
        beat_entries = []
        for b_idx, beat in enumerate(beats):
            wav_path = os.path.join(tmp_dir, f"{sc_slug}_b{b_idx}.wav")
            if can_tts:
                aiff_path = os.path.join(tmp_dir, f"{sc_slug}_b{b_idx}.aiff")
                cmd = [say_bin, "-r", str(rate_wpm), "-o", aiff_path]
                if voice:
                    cmd.extend(["-v", voice])
                cmd.append(beat.tts_text)
                subprocess.run(cmd, check=True)
                subprocess.run([afconv_bin, "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", aiff_path, wav_path],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with wave.open(wav_path, "rb") as w:
                    dur = w.getnframes() / float(w.getframerate())
                dur += 0.25
            else:
                dur = estimate_speech_seconds(beat.tts_text, rate_wpm=rate_wpm)
                wav_path = None
            beat_entries.append((beat, dur, wav_path))
        scene_timings.append(beat_entries)
    return scene_timings, can_tts


def stitch_wav_for_timeline(beat_timeline: list, out_wav: str, total_dur: float, fps: int):
    sr = 24000
    total_samples = int(round(total_dur * sr)) + sr
    master = np.zeros(total_samples, dtype=np.int16)

    for start_t, wav_path in beat_timeline:
        if wav_path and os.path.exists(wav_path):
            with wave.open(wav_path, "rb") as w:
                raw = w.readframes(w.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16)
            s0 = int(round(start_t * sr))
            s1 = min(total_samples, s0 + len(pcm))
            master[s0:s1] = pcm[: s1 - s0]

    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(master.tobytes())


def mux_video_and_audio(silent_mp4: str, wav_path: str, final_mp4: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[WARN] `ffmpeg` not found — keeping silent MP4 + WAV file separately (install ffmpeg via `brew install ffmpeg`).")
        return False
    cmd = [
        ffmpeg, "-y", "-i", silent_mp4, "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-shortest", final_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


# ==============================================================================
# 8. QA VALIDATOR, KEYFRAME MODE & FULL MP4 RENDERER
# ==============================================================================
def fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def validate_layout(fig, sc_id: int) -> list:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []
    boxes = []
    for ax in fig.axes:
        for txt in ax.texts:
            s = txt.get_text().strip()
            if not s:
                continue
            bb = txt.get_window_extent(renderer=renderer)
            if bb.x0 < 2 or bb.x1 > W_PX - 2 or bb.y0 < 142 or bb.y1 > H_PX - 2:
                issues.append(f"Scene {sc_id:02d} out-of-bounds '{s[:28]}': y0={bb.y0:.1f} y1={bb.y1:.1f}")
            boxes.append((s[:28], bb))
    for i in range(len(boxes)):
        t1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            ix0, iy0 = max(b1.x0, b2.x0), max(b1.y0, b2.y0)
            ix1, iy1 = min(b1.x1, b2.x1), min(b1.y1, b2.y1)
            if ix1 > ix0 and iy1 > iy0:
                area = (ix1 - ix0) * (iy1 - iy0)
                min_a = min(b1.width * b1.height, b2.width * b2.height)
                if min_a > 0 and area / min_a > 0.12:
                    issues.append(f"Scene {sc_id:02d} text overlap '{t1}' <-> '{t2}' ({area/min_a*100:.0f}%)")
    return issues


def build_storyboards(kf_paths: list, out_dir: str):
    groups = [
        ("storyboard_1_scenes_01_06.png", "STORYBOARD 1/3 — SHOCKWAVE & INTRADAY ZOOM (SCENES 01–06)", 0, 6),
        ("storyboard_2_scenes_07_12.png", "STORYBOARD 2/3 — ANALYTICS, RSI & CRASH DNA (SCENES 07–12)", 6, 12),
        ("storyboard_3_scenes_13_14.png", "STORYBOARD 3/3 — PROJECTIONS & EXECUTION MAP (SCENES 13–14)", 12, 14),
    ]
    out_sheets = []
    for fname, title, i0, i1 in groups:
        n_items = i1 - i0
        rows = 2 if n_items > 3 else 1
        cols = 3 if n_items > 2 else 2
        fig, axes = plt.subplots(rows, cols, figsize=(19.2, 6.0 * rows), dpi=100, facecolor=BG_SOFT)
        fig.suptitle(title, color=INK_DARK, fontsize=21, fontweight="bold", y=0.97)
        flat_ax = np.atleast_1d(axes).flat
        for k, ax in enumerate(flat_ax):
            g_idx = i0 + k
            if g_idx < i1:
                img = plt.imread(kf_paths[g_idx])
                ax.imshow(img)
                ax.set_title(f"Scene {g_idx+1:02d}: {SCENES[g_idx][1]}", color=COBALT_BLUE, fontsize=12.5, fontweight="bold", pad=6)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(BORDER_LIGHT)
                sp.set_linewidth(1.5)
        plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
        out_p = os.path.join(out_dir, fname)
        fig.savefig(out_p, dpi=100, facecolor=BG_SOFT)
        plt.close(fig)
        out_sheets.append(out_p)
    return out_sheets


def run_keyframes(data: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    kf_paths = []
    all_issues = []
    total_sc = len(SCENES)
    print(f"Rendering {total_sc} White-Canvas Keyframes (1920x1080) -> ./{out_dir}/")

    for idx, (slug, label, fn, beats) in enumerate(SCENES):
        sc_num = idx + 1
        fig = fn(data, 0.90, sc_num, total_sc)
        all_issues.extend(validate_layout(fig, sc_num))
        rgb = fig_to_rgb(fig)
        plt.close(fig)

        final_rgb = composite_caption_and_progress(rgb, beats[-1], 0.78, sc_num / total_sc)
        out_p = os.path.join(out_dir, f"keyframe_{sc_num:02d}_{slug}.png")
        Image.fromarray(final_rgb).save(out_p)
        kf_paths.append(out_p)
        print(f"  [OK] Scene {sc_num:02d}/{total_sc}: {label} -> {out_p}")

    sheets = build_storyboards(kf_paths, out_dir)
    print("\nStoryboard Contact Sheets:")
    for s in sheets:
        print(f"  -> {s}")

    if all_issues:
        print("\n[LAYOUT QA WARNINGS]:")
        for iss in all_issues:
            print("  !", iss)
    else:
        print(f"\n[LAYOUT QA PASSED]: 0 overlaps, 0 out-of-bounds labels across all {total_sc} scenes!")


def run_mp4(data: dict, output_mp4: str, fps: int, voice: Optional[str], rate_wpm: int, use_tts: bool):
    tmp_dir = tempfile.mkdtemp(prefix="nvda_tts_")
    try:
        print("Step 1/3: Synthesizing narration & measuring exact beat timings...")
        scene_timings, has_tts = synthesize_tts_tracks(tmp_dir, voice, rate_wpm, use_tts)

        scene_durs = [sum(d for _, d, _ in b_list) for b_list in scene_timings]
        total_dur = sum(scene_durs)
        print(f"  Total synced duration: {total_dur:.2f}s ({int(round(total_dur * fps))} frames @ {fps}fps)")

        silent_mp4 = os.path.join(tmp_dir, "silent_video.mp4") if has_tts else output_mp4
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(silent_mp4, fourcc, fps, (W_PX, H_PX))

        print("Step 2/3: Rendering animated 1920x1080 frames & synced captions...")
        beat_timeline = []
        cursor_t = 0.0
        total_sc = len(SCENES)

        for idx, ((slug, label, fn, _), b_list) in enumerate(zip(SCENES, scene_timings)):
            sc_num = idx + 1
            sc_dur = sum(d for _, d, _ in b_list)
            n_frames = max(1, int(round(sc_dur * fps)))

            b_windows = []
            local_t = 0.0
            for beat, dur, wav_p in b_list:
                b_windows.append((local_t, local_t + dur, beat))
                if wav_p:
                    beat_timeline.append((cursor_t + local_t, wav_p))
                local_t += dur

            print(f"  Rendering Scene {sc_num:02d}/{total_sc}: {label} ({sc_dur:.1f}s / {n_frames} frames)...")
            for f_i in range(n_frames):
                sec_in_sc = f_i / float(fps)
                t_norm = min(1.0, sec_in_sc / max(0.01, sc_dur))

                active_beat = b_windows[-1][2]
                beat_prog = 1.0
                for t0, t1, bt in b_windows:
                    if t0 <= sec_in_sc <= t1 or bt is b_windows[-1][2]:
                        active_beat = bt
                        beat_prog = (sec_in_sc - t0) / max(0.01, t1 - t0)
                        break

                fig = fn(data, t_norm, sc_num, total_sc)
                rgb = fig_to_rgb(fig)
                plt.close(fig)

                global_prog = (cursor_t + sec_in_sc) / max(0.01, total_dur)
                frame_rgb = composite_caption_and_progress(rgb, active_beat, beat_prog, global_prog)

                fade_sec = 0.25
                if sec_in_sc < fade_sec:
                    a = sec_in_sc / fade_sec
                    frame_rgb = np.clip(255.0 * (1.0 - a) + frame_rgb.astype(np.float32) * a, 0, 255).astype(np.uint8)
                elif (sc_dur - sec_in_sc) < fade_sec:
                    a = (sc_dur - sec_in_sc) / fade_sec
                    frame_rgb = np.clip(255.0 * (1.0 - a) + frame_rgb.astype(np.float32) * a, 0, 255).astype(np.uint8)

                writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            cursor_t += sc_dur

        writer.release()

        if has_tts:
            print("Step 3/3: Stitching WAV audio track & muxing into MP4...")
            master_wav = os.path.join(tmp_dir, "master_narration.wav")
            stitch_wav_for_timeline(beat_timeline, master_wav, total_dur, fps)
            if mux_video_and_audio(silent_mp4, master_wav, output_mp4):
                print(f"\n[DONE] Narrated MP4 saved to: {output_mp4}")
            else:
                shutil.copy2(silent_mp4, output_mp4)
                wav_fallback = os.path.splitext(output_mp4)[0] + "_narration.wav"
                shutil.copy2(master_wav, wav_fallback)
                print(f"\n[DONE] Video saved to {output_mp4} + Audio saved to {wav_fallback}")
        else:
            print(f"\n[DONE] Silent MP4 saved to: {output_mp4}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(
        description="NVDA Crisis, Analytics & Projections Video Generator (Takes actual .csv files)"
    )
    parser.add_argument("pos_csv_2m", nargs="?", default=None, help="Path to 2-minute NVDA CSV (unix,price)")
    parser.add_argument("pos_csv_1h", nargs="?", default=None, help="Path to 1-hour 3-year NVDA CSV (unix,price)")
    parser.add_argument("--csv-2m", dest="opt_csv_2m", default=None, help="Optional named flag for 2-minute CSV")
    parser.add_argument("--csv-1h", dest="opt_csv_1h", default=None, help="Optional named flag for 1-hour CSV")
    parser.add_argument("--mode", choices=["keyframes", "mp4"], default="keyframes",
                        help="'keyframes' outputs 14 PNGs + 3 storyboards; 'mp4' renders full video.")
    parser.add_argument("--outdir", default="nvda_pro_keyframes", help="Directory for keyframes mode")
    parser.add_argument("--output", default="nvda_pro_video.mp4", help="Output MP4 path for mp4 mode")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate (default: 30)")
    parser.add_argument("--voice", default=None, help="Optional macOS `say` voice (default: system default)")
    parser.add_argument("--rate", type=int, default=195, help="macOS `say` speech rate in WPM (default: 195)")
    parser.add_argument("--no-tts", action="store_true", help="Disable macOS TTS synthesis")
    args = parser.parse_args()

    csv_2m = args.opt_csv_2m or args.pos_csv_2m
    csv_1h = args.opt_csv_1h or args.pos_csv_1h
    if not csv_2m or not csv_1h:
        parser.error("Please provide the two actual CSV files: e.g. `python3 nvda_pro_video.py nvda_2min.csv nvda_1hr.csv`")

    print(f"Loading CSV files:\n  2-Min Tape: {csv_2m}\n  1-Hr Macro: {csv_1h}")
    data = build_analytics(csv_2m, csv_1h)

    if args.mode == "keyframes":
        run_keyframes(data, args.outdir)
    else:
        run_mp4(data, args.output, fps=args.fps, voice=args.voice, rate_wpm=args.rate, use_tts=not args.no_tts)


if __name__ == "__main__":
    main()
