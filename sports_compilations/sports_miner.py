#!/usr/bin/env python3
"""
Sports & Highlights Compilation Engine
====================================
General-purpose YouTube clip miner, scene slicer, quality filter, rhythmic
pacing sequencer, and hardware-accelerated multi-transition compiler.

Supports any sport or highlight topic via CLI flags (--subject, --sport,
--query, --short-query, --comp-query, --url) or a .json config file (--config).
"""

import os
import sys

# Suppress macOS dyld / Objective-C runtime class duplication warnings on Apple Silicon
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
os.environ["OBJC_DUPLICATE_CLASS_LOGGING_OK"] = "YES"

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

# ==========================================
# DEPENDENCY CHECKS
# ==========================================
try:
    import cv2
except ImportError:
    print(f"[ERROR] opencv-python missing in {sys.executable}.")
    print(f'Run: {sys.executable} -m pip install -U "scenedetect[opencv]"')
    sys.exit(1)

try:
    from scenedetect import AdaptiveDetector, SceneManager, open_video
except ImportError:
    print(f"[ERROR] scenedetect missing in {sys.executable}.")
    print(f'Run: {sys.executable} -m pip install -U "scenedetect[opencv]"')
    sys.exit(1)

if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    print("[ERROR] ffmpeg and ffprobe must be on PATH. Run: brew install ffmpeg")
    sys.exit(1)


# ==========================================
# CONFIGURATION & SPORT PRESETS
# ==========================================
DEFAULT_SUBJECT = "sports highlights"
SHORT_RESULTS_PER_QUERY = 15
COMP_RESULTS_PER_QUERY = 8
MAX_PLAYLIST_ITEMS = 40

HEATMAP_THRESHOLD = 0.70
MAX_PEAKS_PER_COMP = 4
PAD_BEFORE_SEC = 4.0
PAD_AFTER_SEC = 5.0

SKIP_EDGE_SEC = 12.0          # Skip first/last N seconds of raw full videos
HEATMAP_EDGE_TRIM_SEC = 0.35  # Tiny keyframe buffer for already-bounded heatmap clips
MAX_RAW_SHORT_DUR = 160       # Upper bound for Phase 1 short-clip fishing

MIN_SHORT_CLIP_SEC = 1.8      # Light shorter punch clips lower bound
MAX_SHORT_CLIP_SEC = 3.8      # Light shorter punch clips upper bound
MIN_SCENE_LEN_SEC = 4.5       # Standard/long clip minimum length
MAX_CLIP_DUR_SEC = 13.5       # Max playback length per clip in final edit (0 = uncapped)
MIN_MOTION_SCORE = 1.2        # Standard threshold (preserves slow-motion replays)
MIN_SHORT_MOTION_SCORE = 1.9  # Higher dynamism threshold for light short clips
SHORT_CLIP_RATIO = 0.35       # Target ~35% light shorter clips intermixed with longer plays

CROSSFADE_SEC = 0.40          # Base transition duration for standard cuts
XFADE_BATCH_SIZE = 10         # Clips per FFmpeg CLI fallback batch
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm"}

OUTPUT_PRESETS = {
    "youtube": {"width": 1920, "height": 1080, "fps": 60, "bitrate": 10_000_000, "allow_vertical": False},
    "shorts":  {"width": 1080, "height": 1920, "fps": 60, "bitrate": 10_000_000, "allow_vertical": True},
    "square":  {"width": 1080, "height": 1080, "fps": 60, "bitrate": 9_000_000,  "allow_vertical": True},
    "4k":      {"width": 3840, "height": 2160, "fps": 60, "bitrate": 24_000_000, "allow_vertical": False},
}

SPORT_QUERY_TEMPLATES = {
    "football": {
        "short": ["{s} skills and goals raw clip", "{s} goal replay 4k", "{s} clips for edits"],
        "comp":  ["{s} best goals compilation", "{s} insane skills highlights", "{s} all touches vs"],
    },
    "nba": {
        "short": ["{s} best plays highlights", "{s} dunks and handles replay", "{s} 4k clips for edits"],
        "comp":  ["{s} best plays compilation", "{s} insane highlights mix", "{s} clutch moments highlights"],
    },
    "nfl": {
        "short": ["{s} best plays highlights", "{s} touchdown replay", "{s} 4k clips for edits"],
        "comp":  ["{s} career highlights compilation", "{s} insane plays mix", "{s} best moments highlights"],
    },
    "nhl": {
        "short": ["{s} goals and dangles highlights", "{s} big hits and saves replay", "{s} 4k clips"],
        "comp":  ["{s} best goals and dangles compilation", "{s} insane plays highlights", "{s} season highlights"],
    },
    "mlb": {
        "short": ["{s} home runs highlights", "{s} web gems and strikeouts replay", "{s} 4k clips"],
        "comp":  ["{s} best moments compilation", "{s} insane plays highlights", "{s} season highlights"],
    },
    "ufc": {
        "short": ["{s} knockouts highlights", "{s} best finishes replay", "{s} 4k clips"],
        "comp":  ["{s} best knockouts compilation", "{s} insane finishes highlights", "{s} career highlights"],
    },
    "f1": {
        "short": ["{s} overtakes highlights", "{s} best onboard clips", "{s} 4k clips"],
        "comp":  ["{s} best overtakes compilation", "{s} season highlights", "{s} crazy moments highlights"],
    },
    "tennis": {
        "short": ["{s} best rallies highlights", "{s} hot shots replay", "{s} 4k clips"],
        "comp":  ["{s} best points compilation", "{s} insane rallies highlights"],
    },
    "generic": {
        "short": ["{s} raw clips", "{s} highlights replay", "{s} 4k clips for edits"],
        "comp":  ["{s} best moments compilation", "{s} insane highlights", "{s} top plays mix"],
    },
}

SPORT_ALIASES = {
    "soccer": "football", "futbol": "football", "basketball": "nba",
    "hockey": "nhl", "baseball": "mlb", "mma": "ufc", "boxing": "ufc",
    "motorsport": "f1", "formula 1": "f1",
}

ALL_TRANSITIONS = {
    "fade", "wipe_left", "wipe_right", "wipe_up", "wipe_down",
    "slide_left", "slide_right", "slide_up", "slide_down",
    "whip_left", "whip_right", "zoom_punch", "flash_white",
    "dip_black", "circle_open", "diag_wipe", "cut",
}

TRANSITION_STYLES = {
    "pro-mix": {
        "fast":   ["whip_left", "whip_right", "flash_white", "zoom_punch", "slide_left", "slide_right"],
        "normal": ["wipe_left", "wipe_right", "slide_left", "slide_right", "zoom_punch", "fade", "diag_wipe", "wipe_up", "wipe_down"],
        "accent": ["circle_open", "dip_black"],
    },
    "kinetic": {
        "fast":   ["whip_left", "whip_right", "flash_white", "zoom_punch"],
        "normal": ["whip_left", "whip_right", "slide_left", "slide_right", "zoom_punch", "flash_white", "diag_wipe"],
        "accent": ["circle_open"],
    },
    "broadcast": {
        "fast":   ["slide_left", "slide_right", "wipe_left", "wipe_right"],
        "normal": ["wipe_left", "wipe_right", "slide_left", "slide_right", "fade", "diag_wipe"],
        "accent": ["dip_black", "circle_open"],
    },
    "cinematic": {
        "fast":   ["zoom_punch", "fade", "flash_white"],
        "normal": ["fade", "zoom_punch", "wipe_left", "wipe_right"],
        "accent": ["dip_black"],
    },
    "crossfade": {"fast": ["fade"], "normal": ["fade"], "accent": ["fade"]},
}

TRANSITION_ALIASES = {
    "smooth_left": "slide_left", "smooth_right": "slide_right", "smooth_up": "slide_up", "smooth_down": "slide_down",
    "smoothleft": "slide_left", "smoothright": "slide_right", "wipeleft": "wipe_left", "wiperight": "wipe_right",
    "wipeup": "wipe_up", "wipedown": "wipe_down", "slideleft": "slide_left", "slideright": "slide_right",
    "slideup": "slide_up", "slidedown": "slide_down", "zoomin": "zoom_punch", "zoom": "zoom_punch",
    "flash": "flash_white", "fadewhite": "flash_white", "fadeblack": "dip_black",
    "circleopen": "circle_open", "diagtl": "diag_wipe", "dissolve": "fade", "crossfade": "fade",
}

FFMPEG_XFADE_MAP = {
    "fade": "fade", "wipe_left": "wipeleft", "wipe_right": "wiperight", "wipe_up": "wipeup", "wipe_down": "wipedown",
    "slide_left": "smoothleft", "slide_right": "smoothright", "slide_up": "smoothup", "slide_down": "smoothdown",
    "whip_left": "slideleft", "whip_right": "slideright", "zoom_punch": "zoomin",
    "flash_white": "fadewhite", "dip_black": "fadeblack", "circle_open": "circleopen", "diag_wipe": "diagtl", "cut": "fade",
}

ID_PATTERNS = [
    re.compile(r"^\d{8}_([A-Za-z0-9_-]{11})_"),
    re.compile(r"^([A-Za-z0-9_-]{11})_(?:peak\d+|sec\d+)"),
    re.compile(r"_([A-Za-z0-9_-]{11})_sc\d+"),
    re.compile(r"\[([A-Za-z0-9_-]{11})\]"),
]

ARCHIVE_LOCK = threading.Lock()
META_LOCK = threading.Lock()


# ==========================================
# LIVE TERMINAL PROGRESS UI (ZERO-DEPENDENCY)
# ==========================================
class ProgressUI:
    """Thread-safe TTY progress bar with active worker slots and clean log interleaving."""

    SPINNER = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, title: str, total: int = 0, unit: str = "items", max_workers_shown: int = 4):
        self.title = title
        self.total = max(0, int(total))
        self.unit = unit
        self.completed = 0
        self.extra = ""
        self.max_workers_shown = max_workers_shown
        self.workers: dict[str, str] = {}
        self.start_time = time.monotonic()
        self.lock = threading.Lock()
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._drawn_lines = 0
        self._tick_idx = 0
        self._stop = False
        self._last_non_tty_pct = -1
        self._final_printed = False
        self._ticker: threading.Thread | None = None

    def __enter__(self) -> "ProgressUI":
        if self.is_tty:
            sys.stdout.write("\033[?25l")
            sys.stdout.flush()
            self._ticker = threading.Thread(target=self._tick_loop, daemon=True)
            self._ticker.start()
        self.render()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop = True
        if self._ticker and self._ticker.is_alive():
            self._ticker.join(timeout=0.5)
        with self.lock:
            self._render_locked(final=True)
            if self.is_tty:
                sys.stdout.write("\n\033[?25h")
                sys.stdout.flush()

    def _tick_loop(self):
        while not self._stop:
            time.sleep(0.20)
            with self.lock:
                if not self._stop:
                    self._tick_idx = (self._tick_idx + 1) % len(self.SPINNER)
                    self._render_locked()

    def update(self, advance: int = 0, completed: int | None = None, extra: str | None = None):
        with self.lock:
            self.completed = int(completed) if completed is not None else (self.completed + int(advance))
            if extra is not None:
                self.extra = extra
            self._render_locked()

    def set_worker(self, slot_id: str, text: str | None):
        with self.lock:
            if text is None:
                self.workers.pop(slot_id, None)
            else:
                self.workers[slot_id] = text
            self._render_locked()

    def log(self, msg: str):
        with self.lock:
            if self.is_tty and self._drawn_lines > 0:
                self._clear_locked()
            sys.stdout.write(msg.rstrip("\n") + "\n")
            sys.stdout.flush()
            if self.is_tty:
                self._render_locked()

    def _fmt_eta(self, elapsed: float) -> str:
        if self.total <= 0 or self.completed <= 0:
            return "--:--"
        if self.completed >= self.total:
            return "00:00"
        rate = self.completed / max(0.05, elapsed)
        rem = max(0.0, (self.total - self.completed) / rate)
        m, s = divmod(int(round(rem)), 60)
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _clear_locked(self):
        if self._drawn_lines <= 0:
            return
        if self._drawn_lines > 1:
            sys.stdout.write(f"\033[{self._drawn_lines - 1}A")
        sys.stdout.write("\r")
        for i in range(self._drawn_lines):
            sys.stdout.write("\033[K")
            if i < self._drawn_lines - 1:
                sys.stdout.write("\n")
        if self._drawn_lines > 1:
            sys.stdout.write(f"\033[{self._drawn_lines - 1}A")
        sys.stdout.write("\r")
        self._drawn_lines = 0

    def _render_locked(self, final: bool = False):
        elapsed = time.monotonic() - self.start_time
        cols = shutil.get_terminal_size((100, 24)).columns

        if self.total > 0:
            frac = max(0.0, min(1.0, self.completed / self.total))
            pct = int(round(frac * 100))
            bar_w = max(14, min(28, cols - 68))
            filled = int(round(frac * bar_w))
            bar = "█" * filled + "░" * (bar_w - filled)
            spin = "✓" if (final or self.completed >= self.total) else self.SPINNER[self._tick_idx]
            main_line = (
                f"{spin} {self.title} [{bar}] {pct:3d}% "
                f"({self.completed}/{self.total} {self.unit}) {elapsed:5.1f}s ETA {self._fmt_eta(elapsed)}"
            )
        else:
            spin = "✓" if final else self.SPINNER[self._tick_idx]
            main_line = f"{spin} {self.title} ({self.completed} {self.unit}) {elapsed:5.1f}s"

        if self.extra:
            main_line += f" | {self.extra}"

        if not self.is_tty:
            if self.total > 0:
                pct = int(round(max(0.0, min(1.0, self.completed / self.total)) * 100))
                if final and not self._final_printed:
                    self._final_printed = True
                    sys.stdout.write(main_line + "\n")
                    sys.stdout.flush()
                elif not final and pct >= self._last_non_tty_pct + 20 and self.completed < self.total:
                    self._last_non_tty_pct = pct
                    sys.stdout.write(main_line + "\n")
                    sys.stdout.flush()
            elif final and not self._final_printed:
                self._final_printed = True
                sys.stdout.write(main_line + "\n")
                sys.stdout.flush()
            return

        lines = [main_line[: max(20, cols - 1)]]
        if not final and self.workers:
            for slot_id in sorted(self.workers.keys())[: self.max_workers_shown]:
                lines.append(f"  ├─ {slot_id}: {self.workers[slot_id]}"[: max(20, cols - 1)])

        self._clear_locked()
        for idx, line in enumerate(lines):
            sys.stdout.write("\033[K" + line)
            if idx < len(lines) - 1:
                sys.stdout.write("\n")
        sys.stdout.flush()
        self._drawn_lines = len(lines)

    def render(self):
        with self.lock:
            self._render_locked()


def make_mini_bar(pct: float, width: int = 12) -> str:
    frac = max(0.0, min(1.0, pct / 100.0))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


# ==========================================
# YT-DLP & HARDWARE DETECTION HELPERS
# ==========================================
def resolve_ytdlp_executable() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        __import__("yt_dlp")
        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        print('[ERROR] yt-dlp not found. Run: brew install yt-dlp  (or pip install -U "yt-dlp[default]")')
        sys.exit(1)


def detect_js_runtime() -> tuple[str | None, str]:
    deno = shutil.which("deno")
    if deno:
        return None, f"deno ({deno})"
    for rt in ("node", "quickjs", "bun"):
        path = shutil.which(rt)
        if path:
            return f"{rt}:{path}", f"{rt} ({path})"
    return None, "NONE FOUND (install deno: brew install deno)"


def build_ytdlp_cmd(
    ytdlp_exe: list[str],
    js_runtime_arg: str | None,
    *,
    for_download: bool = False,
    target_height: int = 1080,
) -> list[str]:
    cmd = list(ytdlp_exe) + ["--remote-components", "ejs:github"]
    if js_runtime_arg:
        cmd.extend(["--js-runtimes", js_runtime_arg])
    cmd.extend(["--no-warnings", "--retries", "3", "--fragment-retries", "3", "--extractor-retries", "3", "--sleep-requests", "0.75"])
    if for_download:
        if target_height <= 1080:
            cmd.extend([
                "-t", "mp4",
                "-S", "res:1080,fps:60",
                "-f", "bv*[height<=1080][format_note!*=?AI-upscaled]+ba[format_note!*=?AI-upscaled]/b[height<=1080]/bv*+ba/b",
            ])
        else:
            cmd.extend([
                "--merge-output-format", "mp4",
                "-S", f"res:{target_height},fps:60",
                "-f", f"bv*[height<={target_height}][format_note!*=?AI-upscaled]+ba/b[height<={target_height}]/bv*+ba/b",
            ])
        cmd.extend(["-N", "4"])
    return cmd


def get_fast_encoder_flags(bitrate: int = 10_000_000) -> tuple[list[str], str]:
    test_cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.05", "-c:v", "h264_videotoolbox", "-b:v", "1000k", "-f", "null", "-"]
    b_str = f"{max(2000, bitrate // 1000)}k"
    if subprocess.run(test_cmd, capture_output=True).returncode == 0:
        return (["-c:v", "h264_videotoolbox", "-b:v", b_str, "-pix_fmt", "yuv420p"], "Apple Silicon VideoToolbox (Hardware GPU)")
    return (["-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", "-pix_fmt", "yuv420p"], "libx264 (CPU ultrafast)")


# ==========================================
# QUERY, SPORT PRESET & JSON CONFIG HELPERS
# ==========================================
def infer_sport(subject: str, explicit_sport: str) -> str:
    if explicit_sport and explicit_sport != "auto":
        s = explicit_sport.lower().strip()
        return SPORT_ALIASES.get(s, s if s in SPORT_QUERY_TEMPLATES else "generic")
    low = subject.lower()
    checks = [
        ("nba", ("nba", "dunk", "basketball", "curry", "lebron", "jokic", "lakers", "celtics", "edwards")),
        ("nfl", ("nfl", "touchdown", "quarterback", "mahomes", "super bowl")),
        ("nhl", ("nhl", "hockey", "mcdavid", "ovechkin", "stanley cup", "dangle")),
        ("mlb", ("mlb", "baseball", "ohtani", "home run", "yankees", "dodgers")),
        ("ufc", ("ufc", "mma", "knockout", "boxing", "mcgregor", "pereira")),
        ("f1",  ("f1", "formula 1", "verstappen", "hamilton", "overtake", "grand prix")),
        ("tennis", ("tennis", "alcaraz", "sinner", "djokovic", "wimbledon")),
        ("football", ("mbappe", "messi", "ronaldo", "yamal", "haaland", "soccer", "uefa", "premier league", "la liga", "goal")),
    ]
    for sport, keys in checks:
        if any(k in low for k in keys):
            return sport
    return "generic"


def build_queries_from_config(args: argparse.Namespace, cfg: dict) -> tuple[list[str], list[str], list[str]]:
    short_q: list[str] = []
    comp_q: list[str] = []
    urls: list[str] = []

    def _extend(dst: list[str], items):
        if not items:
            return
        for x in ([items] if isinstance(items, str) else items):
            s = str(x).strip()
            if s and s not in dst:
                dst.append(s)

    _extend(short_q, args.short_query)
    _extend(comp_q, args.comp_query)
    _extend(urls, args.url)

    for q in (args.query or []):
        q = q.strip()
        if q:
            _extend(short_q, [q, f"{q} highlights clip"])
            _extend(comp_q, [f"{q} compilation", f"{q} best moments"])

    _extend(short_q, cfg.get("short_queries"))
    _extend(comp_q, cfg.get("comp_queries"))
    _extend(urls, cfg.get("urls"))

    for q in (cfg.get("queries") or []):
        q = str(q).strip()
        if q:
            _extend(short_q, [q])
            _extend(comp_q, [f"{q} compilation"])

    if not short_q and not comp_q and not urls:
        subject = args.subject or cfg.get("subject") or DEFAULT_SUBJECT
        sport = infer_sport(subject, args.sport or cfg.get("sport") or "auto")
        tpl = SPORT_QUERY_TEMPLATES.get(sport, SPORT_QUERY_TEMPLATES["generic"])
        _extend(short_q, [t.format(s=subject) for t in tpl["short"]])
        _extend(comp_q, [t.format(s=subject) for t in tpl["comp"]])

    return short_q, comp_q, urls


def load_json_config(path: Path | None) -> dict:
    if not path:
        return {}
    if not path.exists():
        print(f"[ERROR] Config JSON not found: {path}")
        sys.exit(1)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[ERROR] Invalid JSON in {path}: {exc}")
        sys.exit(1)
    if isinstance(data, list):
        return {"queries": [str(x) for x in data if str(x).strip()]}
    if isinstance(data, dict):
        return data
    print(f"[ERROR] Config JSON must be an object or array of query strings: {path}")
    sys.exit(1)


def write_example_config(out_path: Path, subject: str, sport: str):
    inferred = infer_sport(subject, sport)
    if inferred == "generic" and sport == "auto":
        inferred = "nba"
        subject = "NBA Poster Dunks & Ankle Breakers"
    tpl = SPORT_QUERY_TEMPLATES.get(inferred, SPORT_QUERY_TEMPLATES["generic"])
    sample = {
        "project": slugify_title(subject, max_len=32).lower(),
        "subject": subject,
        "sport": inferred,
        "queries": [],
        "short_queries": [t.format(s=subject) for t in tpl["short"]],
        "comp_queries": [t.format(s=subject) for t in tpl["comp"]],
        "urls": [],
        "preset": "youtube",
        "target_duration": 510,
        "short_ratio": 0.35,
        "pacing": "wave",
        "transition_style": "pro-mix",
        "crossfade": 0.40,
        "min_short_duration": 1.8,
        "max_short_duration": 3.8,
        "min_duration": 4.5,
        "max_clip_duration": 13.5,
        "skip_edge": 12.0,
        "heatmap_threshold": 0.70,
        "max_peaks_per_comp": 4,
        "short_results_per_query": 15,
        "comp_results_per_query": 8,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    print(f"[OK] Wrote starter config JSON -> {out_path.resolve()}")


# ==========================================
# METADATA, CACHE & ARCHIVE HELPERS
# ==========================================
def extract_yt_id(filename: str) -> str | None:
    for pat in ID_PATTERNS:
        m = pat.search(filename)
        if m:
            return m.group(1)
    return None


def slugify_title(title: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^\w\s-]", " ", title, flags=re.ASCII)
    words = [w for w in re.split(r"[\s_-]+", cleaned) if w]
    slug = "-".join(words)
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or "clip"


def normalize_transition_name(name: str) -> str:
    key = TRANSITION_ALIASES.get(name.strip().lower().replace("-", "_"), name.strip().lower().replace("-", "_"))
    return key if key in ALL_TRANSITIONS else "fade"


def load_json_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_metadata_entries(meta_file: Path, meta_index: dict[str, dict], entries: list[dict]):
    if not entries:
        return
    with META_LOCK:
        for info in entries:
            vid_id = info.get("id")
            if not vid_id:
                continue
            prev = meta_index.get(vid_id, {})
            meta_index[vid_id] = {
                "title": info.get("title") or prev.get("title", "clip"),
                "upload_date": info.get("upload_date") or prev.get("upload_date", ""),
                "uploader": info.get("uploader") or info.get("channel") or prev.get("uploader", ""),
            }
        meta_file.write_text(json.dumps(meta_index, indent=2), encoding="utf-8")


def ingest_info_json(info_json_path: Path, meta_file: Path, meta_index: dict[str, dict]):
    if not info_json_path.exists():
        return
    try:
        data = json.loads(info_json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("id"):
            save_metadata_entries(meta_file, meta_index, [data])
    except (json.JSONDecodeError, OSError):
        pass
    finally:
        try:
            info_json_path.unlink()
        except OSError:
            pass


def backfill_missing_metadata(vid_ids: set[str], meta_file: Path, meta_index: dict[str, dict], ytdlp_exe: list[str], js_runtime_arg: str | None):
    missing = [vid for vid in vid_ids if vid and (vid not in meta_index or not meta_index[vid].get("upload_date"))]
    if not missing:
        return
    base = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg)

    def _lookup(vid: str) -> dict | None:
        res = subprocess.run(base + ["--dump-json", "--skip-download", "--no-playlist", f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, encoding="utf-8")
        for line in res.stdout.splitlines():
            if line.strip().startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    pass
        return None

    fetched = []
    with ProgressUI("Backfilling metadata", total=len(missing), unit="videos") as ui:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(_lookup, vid) for vid in missing]):
                info = fut.result()
                if info:
                    fetched.append(info)
                ui.update(advance=1)
    save_metadata_entries(meta_file, meta_index, fetched)


def cleanup_temp_files(dirs: list[Path]):
    for d in dirs:
        if not d.exists():
            continue
        for pat in ("*.part", "*.ytdl", "*.info.json", "*.temp.*"):
            for tmp in d.glob(pat):
                try:
                    tmp.unlink()
                except OSError:
                    pass


def load_and_sync_archive(archive_file: Path, scan_dirs: list[Path]) -> set[str]:
    archive_file.touch(exist_ok=True)
    ids = {line.strip().split()[1] for line in archive_file.read_text(encoding="utf-8").splitlines() if len(line.strip().split()) == 2}
    new_lines = []
    for d in scan_dirs:
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                vid_id = extract_yt_id(f.name)
                if vid_id and vid_id not in ids:
                    ids.add(vid_id)
                    new_lines.append(f"youtube {vid_id}\n")
    if new_lines:
        with archive_file.open("a", encoding="utf-8") as fh:
            fh.writelines(new_lines)
    return ids


def heal_scened_log(scened_log: Path, scenes_dir: Path, curated_dir: Path) -> set[str]:
    if not scened_log.exists():
        return set()
    existing_scenes = {f.name for f in scenes_dir.glob("*.mp4")}
    existing_curated = {f.name for f in curated_dir.glob("*.mp4")}
    valid_names = set()
    for line in scened_log.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name:
            continue
        stem = Path(name).stem
        vid_id = extract_yt_id(name)
        if any(s.startswith(stem) for s in existing_scenes) or (vid_id and any(vid_id in c for c in existing_curated)):
            valid_names.add(name)
    scened_log.write_text("\n".join(sorted(valid_names)) + ("\n" if valid_names else ""), encoding="utf-8")
    return valid_names


def mark_archived(archive_file: Path, archived_set: set[str], vid_id: str):
    with ARCHIVE_LOCK:
        if vid_id in archived_set:
            return
        with archive_file.open("a", encoding="utf-8") as f:
            f.write(f"youtube {vid_id}\n")
        archived_set.add(vid_id)


def _format_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024.0:
            return f"{n:5.1f}{unit}"
        n /= 1024.0
    return f"{n:5.1f}TiB"


def _parse_ytdlp_progress_line(line: str) -> str | None:
    if not line.startswith("YTDLP_PROG|"):
        return None
    parts = line.split("|")
    if len(parts) < 7:
        return None
    status, dl_s, tot_s, est_s, spd_s, eta_s = parts[1:7]
    if status == "finished":
        return f"[{make_mini_bar(100.0)}] 100% muxing/post-processing..."
    try:
        dl = float(dl_s) if dl_s not in ("", "NA", "None") else 0.0
    except ValueError:
        dl = 0.0
    tot = 0.0
    for cand in (tot_s, est_s):
        if cand not in ("", "NA", "None"):
            try:
                tot = float(cand)
                break
            except ValueError:
                pass
    spd = 0.0
    if spd_s not in ("", "NA", "None"):
        try:
            spd = float(spd_s)
        except ValueError:
            pass
    eta_txt = ""
    if eta_s not in ("", "NA", "None"):
        try:
            sec = int(float(eta_s))
            eta_txt = f" ETA {sec // 60:02d}:{sec % 60:02d}"
        except ValueError:
            pass

    if tot > 0:
        pct = min(100.0, (dl / tot) * 100.0)
        spd_txt = f" {_format_bytes(spd)}/s" if spd > 0 else ""
        return f"[{make_mini_bar(pct)}] {pct:5.1f}% {_format_bytes(dl)}{spd_txt}{eta_txt}"
    if dl > 0:
        spd_txt = f" @ {_format_bytes(spd)}/s" if spd > 0 else ""
        return f"downloading {_format_bytes(dl)}{spd_txt}"
    return "starting stream..."


def _run_ytdlp_streamed(cmd: list[str], ui: ProgressUI, slot_id: str, label: str) -> tuple[int, str]:
    ui.set_worker(slot_id, f"{label} -> resolving...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    tail: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        prog = _parse_ytdlp_progress_line(line)
        if prog:
            ui.set_worker(slot_id, f"{label} {prog}")
        else:
            if "[ffmpeg]" in line or "[Merger]" in line or "[VideoRemuxer]" in line:
                ui.set_worker(slot_id, f"{label} remuxing / cutting...")
            tail.append(line)
            if len(tail) > 12:
                tail.pop(0)
    rc = proc.wait()
    ui.set_worker(slot_id, None)
    return rc, "\n".join(tail)


def _is_entry_landscape(info: dict) -> bool:
    if info.get("media_type") == "short":
        return False
    url = str(info.get("url") or info.get("webpage_url") or "")
    if "/shorts/" in url:
        return False
    ar = info.get("aspect_ratio")
    if ar is not None:
        try:
            return float(ar) >= 0.95
        except (ValueError, TypeError):
            pass
    w, h = info.get("width"), info.get("height")
    if w and h:
        try:
            return float(w) >= float(h) * 0.95
        except (ValueError, TypeError):
            pass
    return True


def _flat_search_or_playlist(target: str, ytdlp_exe: list[str], js_runtime_arg: str | None, max_items: int) -> list[dict]:
    cmd = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg) + ["--flat-playlist", "--dump-json", "--ignore-errors", "--playlist-end", str(max_items), target]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    items = []
    for line in res.stdout.splitlines():
        if line.strip().startswith("{"):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return items


# ==========================================
# PHASE 1: SHORT CLIP FISHING
# ==========================================
def _download_short_one(
    info: dict, short_dir: Path, archive_file: Path, archived_ids: set[str],
    meta_file: Path, meta_index: dict[str, dict], ytdlp_exe: list[str],
    js_runtime_arg: str | None, min_raw_dur: int, max_raw_dur: int,
    allow_vertical: bool, target_height: int, ui: ProgressUI,
) -> tuple[str, str]:
    vid_id = info["id"]
    url = info.get("webpage_url") or info.get("url") or f"https://www.youtube.com/watch?v={vid_id}"
    if not str(url).startswith("http"):
        url = f"https://www.youtube.com/watch?v={vid_id}"

    aspect_expr = "" if allow_vertical else " & media_type != 'short' & aspect_ratio >=? 0.95"
    match_filter = f"duration >= {min_raw_dur} & duration <= {max_raw_dur} & !is_live{aspect_expr}"
    slot_id = f"DL-{threading.get_ident() % 100:02d}"
    out_tpl = str(short_dir / "%(upload_date|00000000)s_%(id)s_%(title).45s.%(ext)s")

    cmd = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg, for_download=True, target_height=target_height) + [
        "--no-playlist", "--write-info-json", "--match-filter", match_filter,
        "--newline", "--progress",
        "--progress-template", "download:YTDLP_PROG|%(progress.status)s|%(progress.downloaded_bytes)s|%(progress.total_bytes)s|%(progress.total_bytes_estimate)s|%(progress.speed)s|%(progress.eta)s",
        "-o", out_tpl, url,
    ]
    rc, log_tail = _run_ytdlp_streamed(cmd, ui, slot_id, f"[{vid_id}]")
    for ij in short_dir.glob(f"*_{vid_id}_*.info.json"):
        ingest_info_json(ij, meta_file, meta_index)

    matches = [p for p in short_dir.glob(f"*_{vid_id}_*.mp4") if p.stat().st_size > 10_000]
    if matches:
        mark_archived(archive_file, archived_ids, vid_id)
        return "OK", f"OK {vid_id} ({matches[0].name})"
    if "does not pass filter" in log_tail:
        return "FILTERED", f"SKIP {vid_id} (filtered: short/aspect/duration)"
    err_hint = log_tail.splitlines()[-1][:90] if log_tail else f"exit {rc}"
    return "FAIL", f"FAIL {vid_id} ({err_hint})"


def fetch_short_clips(
    short_queries: list[str], short_dir: Path, archive_file: Path, archived_ids: set[str],
    meta_file: Path, meta_index: dict[str, dict], ytdlp_exe: list[str], js_runtime_arg: str | None,
    workers: int, short_results: int, min_raw_dur: int, max_raw_dur: int,
    allow_vertical: bool, target_height: int,
):
    if not short_queries:
        return
    print(f"\n[PHASE 1] Fishing highlight clips ({min_raw_dur}s–{max_raw_dur}s) across {len(short_queries)} queries...")
    candidates: dict[str, dict] = {}
    scanned = archived = 0

    with ProgressUI("Phase 1 Search", total=len(short_queries), unit="queries") as ui:
        with ThreadPoolExecutor(max_workers=min(4, len(short_queries))) as pool:
            futs = {pool.submit(_flat_search_or_playlist, f"ytsearch{short_results}:{q}", ytdlp_exe, js_runtime_arg, short_results): q for q in short_queries}
            for fut in as_completed(futs):
                q = futs[fut]
                found = fut.result()
                scanned += len(found)
                save_metadata_entries(meta_file, meta_index, found)
                added = 0
                for info in found:
                    vid_id = info.get("id")
                    if not vid_id:
                        continue
                    if vid_id in archived_ids:
                        archived += 1
                        continue
                    if info.get("live_status") in ("is_live", "is_upcoming"):
                        continue
                    if not allow_vertical and not _is_entry_landscape(info):
                        continue
                    dur = info.get("duration")
                    if dur is not None:
                        try:
                            if float(dur) < min_raw_dur or float(dur) > max_raw_dur:
                                continue
                        except (ValueError, TypeError):
                            pass
                    if vid_id not in candidates:
                        candidates[vid_id] = info
                        added += 1
                ui.log(f"  -> '{q}': {len(found)} scanned -> +{added} queued")
                ui.update(advance=1, extra=f"queued: {len(candidates)}")

    if not candidates:
        print(f"  -> No new short clips to download (scanned {scanned}, already archived {archived}).")
        return

    print(f"  -> Downloading {len(candidates)} new clips across {workers} workers...")
    ok_cnt = 0
    with ProgressUI("Phase 1 Downloads", total=len(candidates), unit="clips", max_workers_shown=workers) as ui:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_download_short_one, info, short_dir, archive_file, archived_ids, meta_file, meta_index,
                            ytdlp_exe, js_runtime_arg, min_raw_dur, max_raw_dur, allow_vertical, target_height, ui)
                for info in candidates.values()
            ]
            for fut in as_completed(futs):
                status, msg = fut.result()
                if status == "OK":
                    ok_cnt += 1
                ui.log(f"     [{msg}]")
                ui.update(advance=1, extra=f"ok: {ok_cnt}")


# ==========================================
# PHASE 2: HEATMAP / CHAPTER PEAK MINING
# ==========================================
def merge_heatmap_peaks(heatmap: list[dict], duration: float, skip_edge: float, threshold: float = HEATMAP_THRESHOLD, max_peaks: int = MAX_PEAKS_PER_COMP) -> list[tuple[float, float, float]]:
    hot = [pt for pt in heatmap if pt.get("value", 0) >= threshold and pt.get("start_time", 0) >= skip_edge and pt.get("end_time", 0) <= (duration - skip_edge)]
    if not hot:
        return []
    hot.sort(key=lambda x: x["start_time"])
    intervals: list[tuple[float, float, float]] = []
    for pt in hot:
        s = max(skip_edge, float(pt["start_time"]) - PAD_BEFORE_SEC)
        e = min(duration - skip_edge, float(pt["end_time"]) + PAD_AFTER_SEC)
        val = float(pt["value"])
        if (e - s) < MIN_SCENE_LEN_SEC:
            continue
        if intervals and s <= intervals[-1][1] + 1.0:
            prev_s, prev_e, prev_val = intervals[-1]
            intervals[-1] = (prev_s, max(prev_e, e), max(prev_val, val))
        else:
            intervals.append((s, e, val))
    intervals.sort(key=lambda x: x[2], reverse=True)
    return intervals[:max_peaks]


def extract_chapter_peaks(chapters: list[dict], duration: float, skip_edge: float, max_peaks: int = MAX_PEAKS_PER_COMP) -> list[tuple[float, float, float]]:
    if not chapters or len(chapters) < 2:
        return []
    peaks: list[tuple[float, float, float]] = []
    for ch in chapters:
        title = str(ch.get("title") or "").lower()
        if any(bad in title for bad in ("intro", "outro", "subscribe", "sponsor", "merch", "credits")):
            continue
        s = max(skip_edge, float(ch.get("start_time") or 0.0))
        e = min(duration - skip_edge, float(ch.get("end_time") or 0.0))
        if (e - s) < MIN_SCENE_LEN_SEC:
            continue
        if (e - s) > 22.0:
            e = s + 18.0
        peaks.append((s, e, 0.75))
        if len(peaks) >= max_peaks:
            break
    return peaks


def sample_interior_peaks(duration: float, skip_edge: float, max_peaks: int = 3) -> list[tuple[float, float, float]]:
    usable = duration - 2 * skip_edge
    if usable < 20.0:
        return []
    peaks = []
    for frac in (0.25, 0.52, 0.78)[:max_peaks]:
        center = skip_edge + usable * frac
        s, e = max(skip_edge, center - 8.0), min(duration - skip_edge, center + 8.0)
        if (e - s) >= MIN_SCENE_LEN_SEC:
            peaks.append((s, e, 0.60))
    return peaks


def _download_single_section_retry(url: str, start_s: float, end_s: float, dst_file: Path, ytdlp_exe: list[str], js_runtime_arg: str | None, target_height: int) -> bool:
    section_arg = f"*{start_s:.1f}-{end_s:.1f}"
    out_tpl = dst_file.with_suffix(".%(ext)s")
    for extra in ([], ["--extractor-args", "youtube:player_client=web_safari,web"]):
        cmd = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg, for_download=True, target_height=target_height) + extra + [
            "--no-playlist", "--download-sections", section_arg, "--force-keyframes-at-cuts", "-o", str(out_tpl), url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and dst_file.exists() and dst_file.stat().st_size > 10_000:
            return True
    return False


def _process_comp_peaks(
    info: dict, peaks: list[tuple[float, float, float]], heatmap_dir: Path,
    archive_file: Path, archived_ids: set[str], ytdlp_exe: list[str],
    js_runtime_arg: str | None, target_height: int, ui: ProgressUI,
) -> str:
    vid_id = info["id"]
    url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid_id}"
    slot_id = f"HM-{threading.get_ident() % 100:02d}"

    final_targets = [(idx, s, e, score, heatmap_dir / f"{vid_id}_peak{idx}_score{int(score * 100)}.mp4") for idx, (s, e, score) in enumerate(peaks, start=1)]
    missing = [t for t in final_targets if not (t[4].exists() and t[4].stat().st_size > 10_000)]

    if missing:
        batch_dir = heatmap_dir / f"_tmp_{vid_id}"
        batch_dir.mkdir(exist_ok=True)
        try:
            sec_flags: list[str] = []
            for _, s, e, _, _ in missing:
                sec_flags.extend(["--download-sections", f"*{s:.1f}-{e:.1f}"])
            out_tpl = str(batch_dir / f"{vid_id}_sec%(section_start)s-%(section_end)s.%(ext)s")
            cmd = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg, for_download=True, target_height=target_height) + [
                "--no-playlist", "--force-keyframes-at-cuts", "--newline", "--progress",
                "--progress-template", "download:YTDLP_PROG|%(progress.status)s|%(progress.downloaded_bytes)s|%(progress.total_bytes)s|%(progress.total_bytes_estimate)s|%(progress.speed)s|%(progress.eta)s",
                "-o", out_tpl,
            ] + sec_flags + [url]
            _run_ytdlp_streamed(cmd, ui, slot_id, f"[{vid_id}] {len(missing)} peaks")

            produced = sorted(p for p in batch_dir.glob(f"{vid_id}_sec*.mp4") if p.stat().st_size > 10_000)
            unmatched = list(missing)
            for prod in produced:
                m = re.search(r"_sec([0-9.]+)-([0-9.]+)", prod.stem)
                matched_idx = None
                if m:
                    p_start = float(m.group(1))
                    best_i = min(range(len(unmatched)), key=lambda i: abs(p_start - unmatched[i][1]), default=None)
                    if best_i is not None:
                        matched_idx = best_i
                elif unmatched:
                    matched_idx = 0
                if matched_idx is not None:
                    _, _, _, _, dst = unmatched.pop(matched_idx)
                    shutil.move(str(prod), str(dst))
        finally:
            shutil.rmtree(batch_dir, ignore_errors=True)

        for idx, s, e, _, dst in missing:
            if not (dst.exists() and dst.stat().st_size > 10_000):
                ui.set_worker(slot_id, f"[{vid_id}] retry peak {idx}...")
                _download_single_section_retry(url, s, e, dst, ytdlp_exe, js_runtime_arg, target_height)
        ui.set_worker(slot_id, None)

    ok_count = sum(1 for _, _, _, _, dst in final_targets if dst.exists() and dst.stat().st_size > 10_000)
    if ok_count > 0:
        mark_archived(archive_file, archived_ids, vid_id)
    return f"{vid_id}: {ok_count}/{len(peaks)} peaks OK"


def fetch_heatmap_moments(
    comp_queries: list[str], direct_urls: list[str], short_dir: Path, heatmap_dir: Path,
    archive_file: Path, archived_ids: set[str], meta_file: Path, meta_index: dict[str, dict],
    ytdlp_exe: list[str], js_runtime_arg: str | None, workers: int, comp_results: int,
    max_playlist_items: int, skip_edge: float, min_raw_dur: int, max_raw_dur: int,
    heatmap_threshold: float, max_peaks: int, allow_vertical: bool, target_height: int,
    fallback_sample_long: bool,
):
    if not comp_queries and not direct_urls:
        return
    print(f"\n[PHASE 2] Mining 'Most Replayed' heatmaps & chapters (ignoring first/last {skip_edge:.0f}s)...")
    search_targets = [f"ytsearch{comp_results}:{q}" for q in comp_queries] + list(direct_urls)
    flat_candidates: dict[str, dict] = {}

    with ProgressUI("Phase 2 Search", total=len(search_targets), unit="sources") as ui:
        with ThreadPoolExecutor(max_workers=min(4, len(search_targets))) as pool:
            futs = {pool.submit(_flat_search_or_playlist, tgt, ytdlp_exe, js_runtime_arg, max_playlist_items): tgt for tgt in search_targets}
            for fut in as_completed(futs):
                tgt = futs[fut]
                found = fut.result()
                save_metadata_entries(meta_file, meta_index, found)
                added = 0
                is_direct = tgt in direct_urls
                for info in found:
                    vid_id = info.get("id")
                    if not vid_id or vid_id in archived_ids or info.get("live_status") in ("is_live", "is_upcoming"):
                        continue
                    if not allow_vertical and not _is_entry_landscape(info):
                        continue
                    dur = info.get("duration")
                    if not is_direct and dur is not None:
                        try:
                            if float(dur) < max_raw_dur or float(dur) > 1500:
                                continue
                        except (ValueError, TypeError):
                            pass
                    if vid_id not in flat_candidates:
                        info["_is_direct"] = is_direct
                        flat_candidates[vid_id] = info
                        added += 1
                ui.log(f"  -> Inspected '{tgt[:60]}': {len(found)} entries -> +{added} candidates")
                ui.update(advance=1, extra=f"candidates: {len(flat_candidates)}")

    if not flat_candidates:
        print("  -> No new compilation candidates found.")
        return

    full_infos: dict[str, dict] = {}
    base_cmd = build_ytdlp_cmd(ytdlp_exe, js_runtime_arg)

    def _fetch_full(vid_id: str, cand: dict) -> dict | None:
        url = cand.get("webpage_url") or cand.get("url") or f"https://www.youtube.com/watch?v={vid_id}"
        if not str(url).startswith("http"):
            url = f"https://www.youtube.com/watch?v={vid_id}"
        res = subprocess.run(base_cmd + ["--dump-json", "--skip-download", "--no-playlist", url], capture_output=True, text=True, encoding="utf-8", errors="replace")
        for line in res.stdout.splitlines():
            if line.strip().startswith("{"):
                try:
                    d = json.loads(line)
                    d["_is_direct"] = cand.get("_is_direct", False)
                    return d
                except json.JSONDecodeError:
                    pass
        return None

    with ProgressUI("Phase 2 Heatmaps", total=len(flat_candidates), unit="videos") as ui:
        with ThreadPoolExecutor(max_workers=min(4, len(flat_candidates))) as pool:
            for fut in as_completed([pool.submit(_fetch_full, vid, info) for vid, info in flat_candidates.items()]):
                info = fut.result()
                if info and info.get("id"):
                    full_infos[info["id"]] = info
                    save_metadata_entries(meta_file, meta_index, [info])
                ui.update(advance=1, extra=f"resolved: {len(full_infos)}")

    jobs: list[tuple[dict, list[tuple[float, float, float]], str]] = []
    direct_shorts: list[dict] = []

    for info in full_infos.values():
        if (not allow_vertical and not _is_entry_landscape(info)) or info.get("is_live"):
            continue
        dur = float(info.get("duration") or 0)
        views = int(info.get("view_count") or 0)
        is_direct = bool(info.get("_is_direct"))
        if is_direct and min_raw_dur <= dur <= max_raw_dur:
            direct_shorts.append(info)
            continue
        if not is_direct and (dur < max_raw_dur or dur > 1500 or views < 10_000):
            continue
        if info.get("heatmap"):
            peaks = merge_heatmap_peaks(info["heatmap"], dur, skip_edge, threshold=heatmap_threshold, max_peaks=max_peaks)
            if peaks:
                jobs.append((info, peaks, "heatmap"))
                continue
        if info.get("chapters"):
            peaks = extract_chapter_peaks(info["chapters"], dur, skip_edge, max_peaks=max_peaks)
            if peaks:
                jobs.append((info, peaks, "chapters"))
                continue
        if fallback_sample_long or (is_direct and dur > max_raw_dur):
            peaks = sample_interior_peaks(dur, skip_edge, max_peaks=min(3, max_peaks))
            if peaks:
                jobs.append((info, peaks, "sampled"))

    if direct_shorts:
        print(f"  -> Downloading {len(direct_shorts)} direct short URLs...")
        with ProgressUI("Direct Shorts", total=len(direct_shorts), unit="clips", max_workers_shown=workers) as ui:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_download_short_one, info, short_dir, archive_file, archived_ids, meta_file, meta_index,
                                    ytdlp_exe, js_runtime_arg, min_raw_dur, max_raw_dur, allow_vertical, target_height, ui) for info in direct_shorts]
                for fut in as_completed(futs):
                    _, msg = fut.result()
                    ui.log(f"     [{msg}]")
                    ui.update(advance=1)

    if not jobs:
        print("  -> No new heatmap/chapter compilations to extract.")
        return

    print(f"  -> Extracting peaks from {len(jobs)} compilations across {workers} workers...")
    with ProgressUI("Phase 2 Peaks", total=len(jobs), unit="videos", max_workers_shown=workers) as ui:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_process_comp_peaks, info, peaks, heatmap_dir, archive_file, archived_ids, ytdlp_exe, js_runtime_arg, target_height, ui): mode for info, peaks, mode in jobs}
            for fut in as_completed(futs):
                ui.log(f"     [HIT:{futs[fut]}] {fut.result()}")
                ui.update(advance=1)


# ==========================================
# PHASE 3: DUAL-TIER SCENE CUTTING
# ==========================================
def _probe_duration_fast(path: Path) -> float:
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)], capture_output=True, text=True, encoding="utf-8")
    try:
        return float(res.stdout.strip())
    except (ValueError, TypeError):
        return 0.0


def _split_long_span(s: float, e: float, max_clip_dur: float, min_long_len: float) -> list[tuple[float, float]]:
    dur = e - s
    if max_clip_dur <= 0 or dur <= max_clip_dur:
        return [(s, e)]
    chunks = max(2, int(math.ceil(dur / max_clip_dur)))
    step = dur / chunks
    if step < min_long_len and chunks > 2:
        chunks -= 1
        step = dur / chunks
    out = [(s + i * step, e if i == chunks - 1 else s + (i + 1) * step) for i in range(chunks)]
    out = [(a, b) for a, b in out if (b - a) >= min_long_len]
    return out if out else [(s, min(e, s + max_clip_dur))]


def _group_scenes_smartly(
    raw_scenes: list, active_start: float, active_end: float,
    min_short_len: float, max_short_len: float, min_long_len: float, max_clip_dur: float, short_ratio: float,
) -> list[tuple[float, float]]:
    active_dur = active_end - active_start
    if active_dur < min_short_len:
        return []
    if active_dur < min_long_len:
        return [(active_start, active_end)]
    if not raw_scenes:
        return _split_long_span(active_start, active_end, max_clip_dur, min_long_len)

    valid_intervals = []
    for sc in raw_scenes:
        s_c, e_c = max(active_start, float(sc[0].get_seconds())), min(active_end, float(sc[1].get_seconds()))
        if (e_c - s_c) >= 0.45:
            valid_intervals.append((s_c, e_c))
    if not valid_intervals:
        return _split_long_span(active_start, active_end, max_clip_dur, min_long_len)

    grouped: list[tuple[float, float]] = []
    cur_start: float | None = None
    cur_end: float | None = None
    short_count = 0

    for s, e in valid_intervals:
        if cur_start is None:
            cur_start = s
        cur_end = e
        seg_dur = cur_end - cur_start
        if seg_dur < min_short_len:
            continue
        if seg_dur <= max_short_len:
            cur_ratio = short_count / max(1, len(grouped))
            if short_ratio > 0.05 and (cur_ratio <= short_ratio or short_count == 0):
                grouped.append((cur_start, cur_end))
                short_count += 1
                cur_start = cur_end = None
            continue
        if seg_dur >= min_long_len:
            grouped.extend(_split_long_span(cur_start, cur_end, max_clip_dur, min_long_len))
            cur_start = cur_end = None

    if cur_start is not None and cur_end is not None:
        if (cur_end - cur_start) >= min_short_len:
            grouped.extend(_split_long_span(cur_start, cur_end, max_clip_dur, min_long_len))
        elif grouped:
            prev_s, _ = grouped[-1]
            if (cur_end - prev_s) <= (max_clip_dur + 2.0 if max_clip_dur > 0 else 999.0):
                grouped[-1] = (prev_s, cur_end)
        elif active_dur >= min_long_len:
            grouped.extend(_split_long_span(active_start, active_end, max_clip_dur, min_long_len))

    return grouped


def _slice_one_video(
    video_path_str: str, scenes_dir_str: str, min_short_len: float, max_short_len: float,
    min_long_len: float, max_clip_dur: float, short_ratio: float, edge_trim: float, keep_audio: bool,
) -> tuple[str, bool, int]:
    video_path, scenes_dir = Path(video_path_str), Path(scenes_dir_str)
    total_dur = _probe_duration_fast(video_path)
    if total_dur < (edge_trim * 2 + min_short_len):
        return (video_path.name, False, 0)

    active_start, active_end = edge_trim, total_dur - edge_trim
    audio_flags = ["-c:a", "aac", "-b:a", "128k"] if keep_audio else ["-an"]

    def _cut(s_sec: float, e_sec: float, dst: Path) -> bool:
        if dst.exists() and dst.stat().st_size > 5_000:
            return True
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-ss", f"{s_sec:.3f}", "-to", f"{e_sec:.3f}", "-i", str(video_path),
            *audio_flags, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", str(dst),
        ]
        return subprocess.run(cmd, capture_output=True).returncode == 0 and dst.exists() and dst.stat().st_size > 5_000

    if (active_end - active_start) <= 8.5:
        dst = scenes_dir / f"{video_path.stem}-Scene-001.mp4"
        ok = _cut(active_start, active_end, dst)
        return (video_path.name, ok, 1 if ok else 0)

    try:
        video = open_video(str(video_path))
        fps = float(video.frame_rate or 30.0)
        scene_manager = SceneManager()
        scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=7.5, min_scene_len=max(18, int(round(fps * max(1.2, min_short_len * 0.8))))))
        scene_manager.detect_scenes(video, show_progress=False)
        grouped = _group_scenes_smartly(scene_manager.get_scene_list(start_in_scene=True), active_start, active_end, min_short_len, max_short_len, min_long_len, max_clip_dur, short_ratio)
        if not grouped:
            return (video_path.name, False, 0)
        created = sum(1 for idx, (s, e) in enumerate(grouped, 1) if _cut(s, e, scenes_dir / f"{video_path.stem}-Scene-{idx:03d}.mp4"))
        return (video_path.name, created > 0, created)
    except Exception as exc:
        return (f"{video_path.name} ({exc})", False, 0)


def slice_into_scenes(
    short_dir: Path, heatmap_dir: Path, base_dir: Path, scenes_dir: Path, curated_dir: Path,
    scened_log: Path, min_short_len: float, max_short_len: float, min_long_len: float,
    max_clip_dur: float, short_ratio: float, workers: int, skip_edge: float, keep_audio: bool,
):
    print(f"\n[PHASE 3] Auto-cutting footage (raw edge skip={skip_edge:.0f}s, heatmap trim={HEATMAP_EDGE_TRIM_SEC:.1f}s)...")
    valid_sliced = heal_scened_log(scened_log, scenes_dir, curated_dir)
    existing_scenes = {f.name for f in scenes_dir.glob("*.mp4")}
    existing_curated = {f.name for f in curated_dir.glob("*.mp4")}
    videos: list[tuple[Path, float]] = []
    seen: set[str] = set()

    for d, edge_trim in ((short_dir, skip_edge), (heatmap_dir, HEATMAP_EDGE_TRIM_SEC), (base_dir, skip_edge)):
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.name not in seen:
                seen.add(p.name)
                vid_id = extract_yt_id(p.name)
                if p.name in valid_sliced and (any(s.startswith(f"{p.stem}-Scene-") for s in existing_scenes) or (vid_id and any(vid_id in c for c in existing_curated))):
                    continue
                videos.append((p, edge_trim))

    if not videos:
        print("  -> All source videos are already sliced.")
        return

    total_scenes = 0
    print(f"  -> Slicing {len(videos)} videos across {workers} CPU workers...")
    with ProgressUI("Phase 3 Slicing", total=len(videos), unit="videos") as ui:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_slice_one_video, str(v), str(scenes_dir), min_short_len, max_short_len, min_long_len, max_clip_dur, short_ratio, edge, keep_audio) for v, edge in videos]
            for fut in as_completed(futs):
                name, ok, count = fut.result()
                if ok and count > 0:
                    total_scenes += count
                    with scened_log.open("a", encoding="utf-8") as f:
                        f.write(name + "\n")
                    ui.log(f"     [SLICED] {name} -> {count} scenes")
                else:
                    ui.log(f"     [SKIPPED] {name} (too short or no valid scenes)")
                ui.update(advance=1, extra=f"scenes: {total_scenes}")


# ==========================================
# PHASE 4: QUALITY FILTER, MOTION PEAK & RENAME
# ==========================================
def _inspect_clip_quality(clip_path_str: str, min_short_dur: float, max_short_dur: float, min_motion: float, min_short_motion: float) -> dict:
    cap = cv2.VideoCapture(clip_path_str)
    if not cap.isOpened():
        return {"path": clip_path_str, "ok": False, "reason": "unreadable"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        cap.release()
        return {"path": clip_path_str, "ok": False, "reason": "invalid_stream"}

    duration = frame_count / fps
    if duration < (min_short_dur - 0.15):
        cap.release()
        return {"path": clip_path_str, "ok": False, "reason": f"too_short({duration:.2f}s)"}

    start_idx, end_idx = max(0, int(frame_count * 0.04)), min(frame_count - 1, int(frame_count * 0.96))
    step = max(1, (end_idx - start_idx) // 13)
    grays, sample_times = [], []
    for i in range(14):
        idx = min(frame_count - 1, start_idx + i * step)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            grays.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)))
            sample_times.append(idx / fps)
    cap.release()

    if len(grays) < 4:
        return {"path": clip_path_str, "ok": False, "reason": "too_few_decoded_frames"}

    means, stds = [float(g.mean()) for g in grays], [float(g.std()) for g in grays]
    n = len(grays)
    if sum(1 for m, s in zip(means, stds) if m < 14.0 or (m < 24.0 and s < 8.0)) / n > 0.45:
        return {"path": clip_path_str, "ok": False, "reason": "all_black"}
    if sum(1 for m, s in zip(means, stds) if m > 240.0 or (m > 225.0 and s < 8.0)) / n > 0.45:
        return {"path": clip_path_str, "ok": False, "reason": "all_white"}
    if sum(1 for s in stds if s < 10.0) / n > 0.50:
        return {"path": clip_path_str, "ok": False, "reason": "solid_card"}

    diffs = [float(cv2.absdiff(grays[i], grays[i - 1]).mean()) for i in range(1, n)]
    avg_diff = sum(diffs) / len(diffs)
    peak_diff = max(diffs)
    p_idx = diffs.index(peak_diff)
    motion_peak_sec = 0.5 * (sample_times[p_idx] + sample_times[p_idx + 1])
    active_ratio = sum(1 for d in diffs if d > 1.2) / len(diffs)

    is_short = duration <= max_short_dur
    req_motion = min_short_motion if is_short else min_motion
    if avg_diff < req_motion or active_ratio < (0.42 if is_short else 0.30):
        return {"path": clip_path_str, "ok": False, "reason": f"low_motion(diff={avg_diff:.2f},active={active_ratio:.0%})"}

    return {
        "path": clip_path_str, "ok": True, "duration": round(duration, 3), "width": width, "height": height,
        "fps": int(round(fps)), "motion": round(avg_diff, 3), "peak_motion": round(peak_diff, 3),
        "motion_peak_sec": round(motion_peak_sec, 3), "tier": "short" if is_short else "long",
    }


def build_informative_name(subject: str, src_name: str, info_dict: dict, meta_index: dict[str, dict], curated_dir: Path) -> Path:
    vid_id = extract_yt_id(src_name) or "local"
    meta = meta_index.get(vid_id, {})
    upload_date = meta.get("upload_date", "") or (re.match(r"^(\d{8})_", src_name).group(1) if re.match(r"^(\d{8})_", src_name) else "nodate")
    raw_title = meta.get("title", "") or re.sub(r"^\d{8}_[A-Za-z0-9_-]{11}_", "", re.sub(r"-Scene-\d+$", "", Path(src_name).stem))
    m_peak = re.search(r"_(peak\d+_score\d+)", src_name)
    src_tag = m_peak.group(1).replace("_score", "-s") if m_peak else "clip"
    m_scene = re.search(r"Scene-(\d+)", src_name)
    scene_tag = f"sc{int(m_scene.group(1)):02d}" if m_scene else "sc01"
    base_name = (
        f"{upload_date}_{slugify_title(subject, 16).lower()}_{slugify_title(raw_title, 34)}_{src_tag}_"
        f"{info_dict.get('tier', 'long')}_{info_dict['duration']:.1f}s_{info_dict['height']}p{info_dict['fps']}_"
        f"mot{int(round(info_dict['motion']))}_{vid_id}_{scene_tag}"
    )
    candidate = curated_dir / f"{base_name}.mp4"
    counter = 2
    while candidate.exists():
        candidate = curated_dir / f"{base_name}_v{counter}.mp4"
        counter += 1
    return candidate


def post_process_clips(
    subject: str, scenes_dir: Path, curated_dir: Path, meta_file: Path, meta_index: dict[str, dict],
    quality_cache_file: Path, ytdlp_exe: list[str], js_runtime_arg: str | None,
    min_short_dur: float, max_short_dur: float, workers: int, recheck: bool = False,
) -> list[dict]:
    print(f"\n[PHASE 4] Post-processing: filtering (>= {min_short_dur:.1f}s, motion peak tagging, smart cache)...")
    q_cache = {} if recheck else load_json_dict(quality_cache_file)
    new_clips = sorted(p for p in scenes_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    existing_curated = sorted(p for p in curated_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not new_clips and not existing_curated:
        print("  -> No clips found to post-process.")
        return []

    found_ids = {extract_yt_id(p.name) for p in new_clips} - {None}
    if found_ids:
        backfill_missing_metadata(found_ids, meta_file, meta_index, ytdlp_exe, js_runtime_arg)

    to_inspect: list[Path] = list(new_clips)
    kept_records: list[dict] = []
    for p in existing_curated:
        st = p.stat()
        entry = q_cache.get(p.name)
        if not recheck and entry and entry.get("ok") and entry.get("size") == st.st_size and abs(float(entry.get("mtime", 0)) - st.st_mtime) < 1.0:
            rec = dict(entry)
            rec["path"] = str(p)
            rec["tier"] = "short" if rec["duration"] <= max_short_dur else "long"
            kept_records.append(rec)
        else:
            to_inspect.append(p)

    if kept_records:
        print(f"  -> {len(kept_records)} existing curated clips verified from cache.")

    dropped = 0
    if to_inspect:
        print(f"  -> Inspecting {len(to_inspect)} clips across {workers} CPU workers...")
        with ProgressUI("Phase 4 Quality", total=len(to_inspect), unit="clips") as ui:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_inspect_clip_quality, str(p), min_short_dur, max_short_dur, MIN_MOTION_SCORE, MIN_SHORT_MOTION_SCORE) for p in to_inspect]
                for fut in as_completed(futs):
                    res = fut.result()
                    src_path = Path(res["path"])
                    if not res["ok"]:
                        ui.log(f"     [DROP] {src_path.name} -> {res['reason']}")
                        src_path.unlink(missing_ok=True)
                        q_cache.pop(src_path.name, None)
                        dropped += 1
                    else:
                        dst_path = build_informative_name(subject, src_path.name, res, meta_index, curated_dir) if src_path.parent != curated_dir else src_path
                        if src_path != dst_path:
                            shutil.move(str(src_path), str(dst_path))
                            ui.log(f"     [KEEP:{res['tier'].upper()}] {dst_path.name}")
                        st = dst_path.stat()
                        rec = dict(res)
                        rec.update({"path": str(dst_path), "size": st.st_size, "mtime": st.st_mtime, "vid_id": extract_yt_id(dst_path.name) or dst_path.stem})
                        q_cache[dst_path.name] = rec
                        kept_records.append(rec)
                    ui.update(advance=1, extra=f"kept:{len(kept_records)} drop:{dropped}")

    existing_names = {Path(r["path"]).name for r in kept_records}
    q_cache = {k: v for k, v in q_cache.items() if k in existing_names}
    for r in kept_records:
        r.setdefault("vid_id", extract_yt_id(Path(r["path"]).name) or Path(r["path"]).stem)
    quality_cache_file.write_text(json.dumps(q_cache, indent=2), encoding="utf-8")

    short_n = sum(1 for r in kept_records if r["duration"] <= max_short_dur)
    print(f"  -> Curated pool ready: {len(kept_records)} clips ({short_n} short punch, {len(kept_records) - short_n} medium/long), {dropped} rejected.")
    return sorted(kept_records, key=lambda r: r["path"])


def load_curated_records_fast(curated_dir: Path, quality_cache_file: Path, min_short_dur: float, max_short_dur: float, workers: int) -> list[dict]:
    q_cache = load_json_dict(quality_cache_file)
    files = sorted(p for p in curated_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    records, uncached = [], []
    for p in files:
        st, entry = p.stat(), q_cache.get(p.name)
        if entry and entry.get("ok") and entry.get("size") == st.st_size:
            rec = dict(entry)
            rec.update({"path": str(p), "tier": "short" if rec["duration"] <= max_short_dur else "long"})
            rec.setdefault("vid_id", extract_yt_id(p.name) or p.stem)
            records.append(rec)
        else:
            uncached.append(p)

    if uncached:
        with ProgressUI("Scanning curated cache", total=len(uncached), unit="clips") as ui:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for fut in as_completed([pool.submit(_inspect_clip_quality, str(p), min_short_dur, max_short_dur, MIN_MOTION_SCORE, MIN_SHORT_MOTION_SCORE) for p in uncached]):
                    res = fut.result()
                    if res["ok"]:
                        p = Path(res["path"])
                        st = p.stat()
                        rec = dict(res)
                        rec.update({"size": st.st_size, "mtime": st.st_mtime, "vid_id": extract_yt_id(p.name) or p.stem})
                        q_cache[p.name] = rec
                        records.append(rec)
                    ui.update(advance=1)
        quality_cache_file.write_text(json.dumps(q_cache, indent=2), encoding="utf-8")
    return sorted(records, key=lambda r: r["path"])


# ==========================================
# PHASE 5A: RHYTHMIC PACING & TRANSITION PLANNER
# ==========================================
def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _pick_centered_window(dur: float, peak_sec: float, target_len: float) -> tuple[float, float]:
    if target_len <= 0 or dur <= target_len + 0.15:
        return (-1.0, -1.0)
    start = _clamp(peak_sec - target_len * 0.5, 0.0, dur - target_len)
    return (round(start, 3), round(start + target_len, 3))


def build_compilation_plan(
    records: list[dict], *, max_clips: int | None, target_duration: float | None,
    pacing: str, short_ratio: float, min_short_dur: float, max_short_dur: float,
    max_clip_dur: float, transition_style: str, explicit_transitions: list[str] | None,
    base_fade_dur: float, seed: int | None,
) -> list[dict]:
    if not records:
        return []
    rng = random.Random(seed)
    target_short_ratio = {"kinetic": max(short_ratio, 0.48), "story": min(short_ratio, 0.22)}.get(pacing, short_ratio)

    shorts_raw = [dict(r) for r in records if r["duration"] <= max_short_dur]
    longs_raw = [dict(r) for r in records if r["duration"] > max_short_dur]
    rng.shuffle(shorts_raw)
    rng.shuffle(longs_raw)

    def _prep_long(r: dict) -> dict:
        dur = float(r["duration"])
        peak = float(r.get("motion_peak_sec", dur * 0.5))
        t_s, t_e = _pick_centered_window(dur, peak, max_clip_dur) if (max_clip_dur > 0 and dur > max_clip_dur) else (-1.0, -1.0)
        return {"path": r["path"], "vid_id": r["vid_id"], "motion": float(r.get("motion", 2.0)),
                "trim_start": t_s, "trim_end": t_e, "play_dur": (t_e - t_s) if t_s >= 0 else dur, "is_short": False}

    def _prep_short(r: dict) -> dict:
        return {"path": r["path"], "vid_id": r["vid_id"], "motion": float(r.get("motion", 2.5)),
                "trim_start": -1.0, "trim_end": -1.0, "play_dur": float(r["duration"]), "is_short": True}

    short_pool = [_prep_short(r) for r in shorts_raw]
    long_pool = [_prep_long(r) for r in longs_raw]

    # Carve non-destructive peak-action short stinger slices if natural short pool is sparse
    if pacing != "random" and target_short_ratio > 0.05 and len(long_pool) >= 4:
        desired_shorts = max(1, int(round(len(records) * target_short_ratio)))
        if len(short_pool) < desired_shorts // 2:
            long_by_mot = sorted(longs_raw, key=lambda r: float(r.get("motion", 0)), reverse=True)
            needed = min(len(long_by_mot) // 4, desired_shorts - len(short_pool))
            borrowed = set()
            for r in long_by_mot[:needed]:
                dur = float(r["duration"])
                if dur < 5.5:
                    continue
                burst = round(rng.uniform(max(2.1, min_short_dur), min(3.2, max_short_dur)), 2)
                t_s, t_e = _pick_centered_window(dur, float(r.get("motion_peak_sec", dur * 0.5)), burst)
                if t_s >= 0:
                    borrowed.add(r["path"])
                    short_pool.append({"path": r["path"], "vid_id": r["vid_id"], "motion": float(r.get("motion", 2.5)),
                                       "trim_start": t_s, "trim_end": t_e, "play_dur": round(t_e - t_s, 3), "is_short": True})
            if borrowed:
                long_pool = [item for item in long_pool if item["path"] not in borrowed]
                rng.shuffle(short_pool)

    def _pop_diverse(pool: list[dict], recent_vids: list[str]) -> dict | None:
        if not pool:
            return None
        for gap in (3, 2, 1, 0):
            blocked = set(recent_vids[-gap:]) if gap > 0 else set()
            for i, item in enumerate(pool):
                if item["vid_id"] not in blocked:
                    return pool.pop(i)
        return pool.pop(0)

    sequence, recent_vids = [], []
    est_total_dur = 0.0

    # Hook opener: strong medium clip for retention
    if pacing != "random" and long_pool:
        openers = [x for x in long_pool if 4.0 <= x["play_dur"] <= 8.0]
        if openers:
            best = max(openers, key=lambda x: x["motion"])
            long_pool.remove(best)
            sequence.append(best)
            recent_vids.append(best["vid_id"])
            est_total_dur += best["play_dur"]

    short_streak = long_streak = 0
    while short_pool or long_pool:
        if (max_clips and len(sequence) >= max_clips) or (target_duration and sequence and est_total_dur >= target_duration):
            break
        if pacing == "random":
            use_short = bool(short_pool) and (not long_pool or rng.random() < target_short_ratio)
        else:
            cur_frac = sum(1 for x in sequence if x["is_short"]) / max(1, len(sequence))
            if not long_pool:
                use_short = True
            elif not short_pool or short_streak >= 2:
                use_short = False
            elif long_streak >= 2:
                use_short = True
            else:
                use_short = rng.random() < (0.75 if cur_frac < target_short_ratio else 0.25)

        primary, fallback = (short_pool, long_pool) if use_short else (long_pool, short_pool)
        pick = _pop_diverse(primary, recent_vids) or _pop_diverse(fallback, recent_vids)
        if not pick:
            break
        sequence.append(pick)
        recent_vids.append(pick["vid_id"])
        short_streak = (short_streak + 1) if pick["is_short"] else 0
        long_streak = 0 if pick["is_short"] else (long_streak + 1)
        overlap = _clamp(base_fade_dur * (0.55 if pick["is_short"] else 1.0), 0.16, 0.55) if len(sequence) > 1 else 0.0
        est_total_dur += max(0.5, pick["play_dur"] - overlap)

    if explicit_transitions:
        clist = [normalize_transition_name(t) for t in explicit_transitions]
        palette = {"fast": clist, "normal": clist, "accent": clist}
    else:
        palette = TRANSITION_STYLES.get(transition_style, TRANSITION_STYLES["pro-mix"])

    last_trans = ""
    for i, item in enumerate(sequence):
        if i == len(sequence) - 1:
            item["trans_type"], item["trans_dur"] = "cut", 0.0
            continue
        nxt = sequence[i + 1]
        is_fast = item["is_short"] or nxt["is_short"]
        pool_c = palette["accent"] if (not explicit_transitions and not is_fast and i > 2 and i % 8 == 0 and palette["accent"]) else (palette["fast"] if is_fast else palette["normal"])
        choices = [t for t in pool_c if t != last_trans] or pool_c
        t_name = rng.choice(choices)
        last_trans = t_name

        if t_name == "cut":
            t_dur = 0.0
        elif t_name == "flash_white":
            t_dur = _clamp(base_fade_dur * 0.50, 0.16, 0.24)
        elif is_fast:
            t_dur = _clamp(base_fade_dur * 0.55, 0.16, 0.28)
        elif t_name in ("circle_open", "dip_black"):
            t_dur = _clamp(base_fade_dur * 1.15, 0.35, 0.65)
        else:
            t_dur = _clamp(base_fade_dur, 0.25, 0.65)

        t_dur = min(t_dur, 0.35 * min(item["play_dur"], nxt["play_dur"]))
        if t_dur < 0.08:
            t_name, t_dur = "cut", 0.0
        item["trans_type"], item["trans_dur"] = t_name, round(t_dur, 3)

    return sequence


# ==========================================
# PHASE 5B: NATIVE C++ MULTI-TRANSITION ENGINE
# ==========================================
_CPP_COMPILER_SOURCE = r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

static int g_out_w = 1920;
static int g_out_h = 1080;
static int g_out_fps = 60;
static size_t g_y_size = 1920 * 1080;
static size_t g_uv_size = 960 * 540;
static size_t g_yuv_size = g_y_size + 2 * g_uv_size;

struct EdlEntry {
    std::string path;
    double trim_start = -1.0;
    double trim_end = -1.0;
    std::string trans_type = "fade";
    double trans_dur = 0.4;
};

static inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static inline float ease_in_out_cubic(float t) { t = clamp01(t); return t < 0.5f ? 4.0f * t * t * t : 1.0f - 0.5f * std::pow(-2.0f * t + 2.0f, 3.0f); }
static inline float ease_in_out_quint(float t) { t = clamp01(t); return t < 0.5f ? 16.0f * t * t * t * t * t : 1.0f - 0.5f * std::pow(-2.0f * t + 2.0f, 5.0f); }
static inline float ease_out_quad(float t) { t = clamp01(t); return 1.0f - (1.0f - t) * (1.0f - t); }

class BufferPool {
public:
    static BufferPool& instance() { static BufferPool pool; return pool; }
    std::shared_ptr<std::vector<uint8_t>> acquire() {
        std::unique_ptr<std::vector<uint8_t>> raw;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!stack_.empty()) { raw = std::move(stack_.back()); stack_.pop_back(); }
        }
        if (!raw || raw->size() != g_yuv_size) raw = std::make_unique<std::vector<uint8_t>>(g_yuv_size);
        std::vector<uint8_t>* ptr = raw.release();
        return std::shared_ptr<std::vector<uint8_t>>(ptr, [this](std::vector<uint8_t>* p) {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stack_.size() < 72 && p->size() == g_yuv_size) stack_.push_back(std::unique_ptr<std::vector<uint8_t>>(p));
            else delete p;
        });
    }
private:
    std::mutex mtx_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> stack_;
};

struct NormFrame { std::shared_ptr<std::vector<uint8_t>> yuv; };

// Safe black-bar detector: defers on dark fade-in frames and caps extreme crops
static bool detect_black_borders(const uint8_t* y_data, int linesize, int w, int h,
                                 int& crop_l, int& crop_r, int& crop_t, int& crop_b) {
    crop_l = crop_r = crop_t = crop_b = 0;
    uint64_t int_sum = 0; int int_cnt = 0;
    for (int y = h / 4; y < (3 * h) / 4; y += 16) {
        const uint8_t* row = y_data + y * linesize;
        for (int x = w / 4; x < (3 * w) / 4; x += 16) { int_sum += row[x]; ++int_cnt; }
    }
    if (int_cnt == 0 || (int_sum / int_cnt) < 28) return false;

    const int max_y = static_cast<int>(h * 0.28), max_x = static_cast<int>(w * 0.28), thresh = 21;
    for (int y = 0; y < max_y; ++y) {
        uint32_t sum = 0; int cnt = 0; const uint8_t* row = y_data + y * linesize;
        for (int x = 0; x < w; x += 8) { sum += row[x]; ++cnt; }
        if ((sum / std::max(1, cnt)) > thresh) break;
        crop_t = y + 1;
    }
    for (int y = h - 1; y >= h - max_y; --y) {
        uint32_t sum = 0; int cnt = 0; const uint8_t* row = y_data + y * linesize;
        for (int x = 0; x < w; x += 8) { sum += row[x]; ++cnt; }
        if ((sum / std::max(1, cnt)) > thresh) break;
        crop_b = h - y;
    }
    for (int x = 0; x < max_x; ++x) {
        uint32_t sum = 0; int cnt = 0;
        for (int y = crop_t; y < h - crop_b; y += 8) { sum += y_data[y * linesize + x]; ++cnt; }
        if ((sum / std::max(1, cnt)) > thresh) break;
        crop_l = x + 1;
    }
    for (int x = w - 1; x >= w - max_x; --x) {
        uint32_t sum = 0; int cnt = 0;
        for (int y = crop_t; y < h - crop_b; y += 8) { sum += y_data[y * linesize + x]; ++cnt; }
        if ((sum / std::max(1, cnt)) > thresh) break;
        crop_r = w - x;
    }
    crop_l &= ~1; crop_r &= ~1; crop_t &= ~1; crop_b &= ~1;
    if (w - crop_l - crop_r < w / 2 || h - crop_t - crop_b < h / 2) crop_l = crop_r = crop_t = crop_b = 0;
    return true;
}

static inline void blend_plane_u8(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t count, int w_b_256) {
    const int w_a_256 = 256 - w_b_256;
    size_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const uint16_t wa = static_cast<uint16_t>(w_a_256), wb = static_cast<uint16_t>(w_b_256);
    for (; i + 16 <= count; i += 16) {
        uint8x16_t va = vld1q_u8(a + i), vb = vld1q_u8(b + i);
        uint16x8_t lo = vmlaq_n_u16(vmulq_n_u16(vmovl_u8(vget_low_u8(va)), wa), vmovl_u8(vget_low_u8(vb)), wb);
        uint16x8_t hi = vmlaq_n_u16(vmulq_n_u16(vmovl_u8(vget_high_u8(va)), wa), vmovl_u8(vget_high_u8(vb)), wb);
        vst1q_u8(dst + i, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
    }
#endif
    for (; i < count; ++i) dst[i] = static_cast<uint8_t>((a[i] * w_a_256 + b[i] * w_b_256 + 128) >> 8);
}

static void copy_yuv_to_avframe(const uint8_t* src, AVFrame* dst) {
    if (dst->linesize[0] == g_out_w) std::memcpy(dst->data[0], src, g_y_size);
    else for (int y = 0; y < g_out_h; ++y) std::memcpy(dst->data[0] + y * dst->linesize[0], src + y * g_out_w, g_out_w);
    const uint8_t* su = src + g_y_size, *sv = su + g_uv_size;
    const int cw = g_out_w / 2, ch = g_out_h / 2;
    if (dst->linesize[1] == cw) std::memcpy(dst->data[1], su, g_uv_size);
    else for (int y = 0; y < ch; ++y) std::memcpy(dst->data[1] + y * dst->linesize[1], su + y * cw, cw);
    if (dst->linesize[2] == cw) std::memcpy(dst->data[2], sv, g_uv_size);
    else for (int y = 0; y < ch; ++y) std::memcpy(dst->data[2] + y * dst->linesize[2], sv + y * cw, cw);
}

static void blend_yuv_to_avframe(const uint8_t* a, const uint8_t* b, AVFrame* dst, int w_b_256) {
    if (dst->linesize[0] == g_out_w) blend_plane_u8(dst->data[0], a, b, g_y_size, w_b_256);
    else for (int y = 0; y < g_out_h; ++y) blend_plane_u8(dst->data[0] + y * dst->linesize[0], a + y * g_out_w, b + y * g_out_w, g_out_w, w_b_256);
    const uint8_t* au = a + g_y_size, *bu = b + g_y_size, *av = au + g_uv_size, *bv = bu + g_uv_size;
    const int cw = g_out_w / 2, ch = g_out_h / 2;
    if (dst->linesize[1] == cw) blend_plane_u8(dst->data[1], au, bu, g_uv_size, w_b_256);
    else for (int y = 0; y < ch; ++y) blend_plane_u8(dst->data[1] + y * dst->linesize[1], au + y * cw, bu + y * cw, cw, w_b_256);
    if (dst->linesize[2] == cw) blend_plane_u8(dst->data[2], av, bv, g_uv_size, w_b_256);
    else for (int y = 0; y < ch; ++y) blend_plane_u8(dst->data[2] + y * dst->linesize[2], av + y * cw, bv + y * cw, cw, w_b_256);
}

static void blend_solid_yuv(const uint8_t* src, AVFrame* dst, uint8_t cy, uint8_t cu, uint8_t cv, int w_col) {
    const int ws = 256 - w_col, yb = cy * w_col + 128, ub = cu * w_col + 128, vb = cv * w_col + 128;
    for (int y = 0; y < g_out_h; ++y) {
        const uint8_t* s = src + y * g_out_w; uint8_t* d = dst->data[0] + y * dst->linesize[0];
        for (int x = 0; x < g_out_w; ++x) d[x] = static_cast<uint8_t>((s[x] * ws + yb) >> 8);
    }
    const uint8_t* su = src + g_y_size, *sv = su + g_uv_size;
    const int cw = g_out_w / 2, ch = g_out_h / 2;
    for (int y = 0; y < ch; ++y) {
        const uint8_t* rsu = su + y * cw, *rsv = sv + y * cw;
        uint8_t* rdu = dst->data[1] + y * dst->linesize[1], *rdv = dst->data[2] + y * dst->linesize[2];
        for (int x = 0; x < cw; ++x) {
            rdu[x] = static_cast<uint8_t>((rsu[x] * ws + ub) >> 8);
            rdv[x] = static_cast<uint8_t>((rsv[x] * ws + vb) >> 8);
        }
    }
}

static void render_wipe_or_diag(const uint8_t* a, const uint8_t* b, AVFrame* dst, float t, int mode) {
    float e = ease_in_out_cubic(t);
    const float feather = 0.055f;
    auto proc = [&](const uint8_t* pa, const uint8_t* pb, uint8_t* pd, int ls, int w, int h) {
        const int fp = std::max(4, static_cast<int>(w * feather));
        for (int y = 0; y < h; ++y) {
            const uint8_t* ra = pa + y * w, *rb = pb + y * w; uint8_t* rd = pd + y * ls;
            if (mode == 0 || mode == 1) {
                float pos = e * (w + fp);
                for (int x = 0; x < w; ++x) {
                    float c = (mode == 0) ? static_cast<float>(w - 1 - x) : static_cast<float>(x);
                    float d = (pos - c) / static_cast<float>(fp);
                    if (d <= 0.0f) rd[x] = ra[x];
                    else if (d >= 1.0f) rd[x] = rb[x];
                    else { int wb = static_cast<int>(d * 256.0f); rd[x] = static_cast<uint8_t>((ra[x] * (256 - wb) + rb[x] * wb + 128) >> 8); }
                }
            } else if (mode == 2 || mode == 3) {
                float pos = e * (h + fp), c = (mode == 2) ? static_cast<float>(h - 1 - y) : static_cast<float>(y);
                float d = (pos - c) / static_cast<float>(fp);
                if (d <= 0.0f) std::memcpy(rd, ra, w);
                else if (d >= 1.0f) std::memcpy(rd, rb, w);
                else blend_plane_u8(rd, ra, rb, w, static_cast<int>(d * 256.0f));
            } else {
                float yn = static_cast<float>(y) / std::max(1, h), pos = e * (2.0f + 2.0f * feather) - feather;
                for (int x = 0; x < w; ++x) {
                    float d = (pos - (static_cast<float>(x) / std::max(1, w) + yn)) / (2.0f * feather);
                    if (d <= 0.0f) rd[x] = ra[x];
                    else if (d >= 1.0f) rd[x] = rb[x];
                    else { int wb = static_cast<int>(d * 256.0f); rd[x] = static_cast<uint8_t>((ra[x] * (256 - wb) + rb[x] * wb + 128) >> 8); }
                }
            }
        }
    };
    proc(a, b, dst->data[0], dst->linesize[0], g_out_w, g_out_h);
    proc(a + g_y_size, b + g_y_size, dst->data[1], dst->linesize[1], g_out_w / 2, g_out_h / 2);
    proc(a + g_y_size + g_uv_size, b + g_y_size + g_uv_size, dst->data[2], dst->linesize[2], g_out_w / 2, g_out_h / 2);
}

static void render_slide_horiz(const uint8_t* a, const uint8_t* b, AVFrame* dst, float t, bool push_left, bool whip) {
    float e = whip ? ease_in_out_quint(t) : ease_in_out_cubic(t);
    const float blur_s = whip ? std::sin(clamp01(t) * 3.14159265f) : 0.0f;
    auto proc = [&](const uint8_t* pa, const uint8_t* pb, uint8_t* pd, int ls, int w, int h, bool blur_y) {
        int shift = std::clamp(static_cast<int>(std::lround(e * w)), 0, w);
        int sp = push_left ? (w - shift) : shift, seam_h = blur_y ? 8 : 4;
        for (int y = 0; y < h; ++y) {
            const uint8_t* ra = pa + y * w, *rb = pb + y * w; uint8_t* rd = pd + y * ls;
            if (push_left) {
                if (sp > 0) std::memcpy(rd, ra + (w - sp), sp);
                if (sp < w) std::memcpy(rd + sp, rb, w - sp);
            } else {
                if (sp > 0) std::memcpy(rd, rb + (w - sp), sp);
                if (sp < w) std::memcpy(rd + sp, ra, w - sp);
            }
            if (shift > 0 && shift < w) {
                int s0 = std::max(0, sp - seam_h), s1 = std::min(w, sp + seam_h), span = std::max(1, s1 - s0);
                for (int x = s0; x < s1; ++x) {
                    int wb = ((x - s0) * 256) / span;
                    uint8_t lv = push_left ? ra[std::clamp((w - sp) + x, 0, w - 1)] : rb[std::clamp((w - sp) + x, 0, w - 1)];
                    uint8_t rv = push_left ? rb[std::clamp(x - sp, 0, w - 1)] : ra[std::clamp(x - sp, 0, w - 1)];
                    rd[x] = static_cast<uint8_t>((lv * (256 - wb) + rv * wb + 128) >> 8);
                }
            }
            if (blur_y && blur_s > 0.25f) {
                int k = static_cast<int>(blur_s * 200.0f); uint8_t prev = rd[0];
                for (int x = 1; x < w - 1; ++x) {
                    uint8_t cur = rd[x], sm = static_cast<uint8_t>((prev + (cur << 1) + rd[x + 1]) >> 2);
                    rd[x] = static_cast<uint8_t>((cur * (256 - k) + sm * k + 128) >> 8);
                    prev = cur;
                }
            }
        }
    };
    proc(a, b, dst->data[0], dst->linesize[0], g_out_w, g_out_h, true);
    proc(a + g_y_size, b + g_y_size, dst->data[1], dst->linesize[1], g_out_w / 2, g_out_h / 2, false);
    proc(a + g_y_size + g_uv_size, b + g_y_size + g_uv_size, dst->data[2], dst->linesize[2], g_out_w / 2, g_out_h / 2, false);
}

static void render_slide_vert(const uint8_t* a, const uint8_t* b, AVFrame* dst, float t, bool push_up) {
    float e = ease_in_out_cubic(t);
    auto proc = [&](const uint8_t* pa, const uint8_t* pb, uint8_t* pd, int ls, int w, int h, int seam_h) {
        int shift = std::clamp(static_cast<int>(std::lround(e * h)), 0, h), sp = push_up ? (h - shift) : shift;
        const uint8_t* top_s = push_up ? pa : pb, *bot_s = push_up ? pb : pa;
        for (int y = 0; y < h; ++y) {
            uint8_t* rd = pd + y * ls;
            if (shift > 0 && shift < h && y >= sp - seam_h && y < sp + seam_h) {
                int wb = ((y - (sp - seam_h)) * 256) / std::max(1, 2 * seam_h);
                blend_plane_u8(rd, top_s + std::clamp((h - sp) + y, 0, h - 1) * w, bot_s + std::clamp(y - sp, 0, h - 1) * w, w, wb);
            } else if (y < sp) std::memcpy(rd, top_s + ((h - sp) + y) * w, w);
            else std::memcpy(rd, bot_s + (y - sp) * w, w);
        }
    };
    proc(a, b, dst->data[0], dst->linesize[0], g_out_w, g_out_h, 6);
    proc(a + g_y_size, b + g_y_size, dst->data[1], dst->linesize[1], g_out_w / 2, g_out_h / 2, 3);
    proc(a + g_y_size + g_uv_size, b + g_y_size + g_uv_size, dst->data[2], dst->linesize[2], g_out_w / 2, g_out_h / 2, 3);
}

static void render_zoom_punch(const uint8_t* a, const uint8_t* b, AVFrame* dst, float t) {
    float e = ease_in_out_cubic(t);
    int w_b = std::clamp(static_cast<int>(std::lround(e * 256.0f)), 0, 256), w_a = 256 - w_b;
    float sa = 1.0f + 0.14f * e, sb = 1.12f - 0.12f * e;
    auto proc = [&](const uint8_t* pa, const uint8_t* pb, uint8_t* pd, int ls, int w, int h) {
        const int cx = w / 2, cy = h / 2, isa = static_cast<int>((1.0f / sa) * 65536.0f), isb = static_cast<int>((1.0f / sb) * 65536.0f);
        std::vector<int> xa(w), xb(w);
        for (int x = 0; x < w; ++x) {
            xa[x] = std::clamp(cx + (((x - cx) * isa) >> 16), 0, w - 1);
            xb[x] = std::clamp(cx + (((x - cx) * isb) >> 16), 0, w - 1);
        }
        for (int y = 0; y < h; ++y) {
            int ya = std::clamp(cy + (((y - cy) * isa) >> 16), 0, h - 1), yb = std::clamp(cy + (((y - cy) * isb) >> 16), 0, h - 1);
            const uint8_t* ra = pa + ya * w, *rb = pb + yb * w; uint8_t* rd = pd + y * ls;
            for (int x = 0; x < w; ++x) rd[x] = static_cast<uint8_t>((ra[xa[x]] * w_a + rb[xb[x]] * w_b + 128) >> 8);
        }
    };
    proc(a, b, dst->data[0], dst->linesize[0], g_out_w, g_out_h);
    proc(a + g_y_size, b + g_y_size, dst->data[1], dst->linesize[1], g_out_w / 2, g_out_h / 2);
    proc(a + g_y_size + g_uv_size, b + g_y_size + g_uv_size, dst->data[2], dst->linesize[2], g_out_w / 2, g_out_h / 2);
}

static void render_circle_open(const uint8_t* a, const uint8_t* b, AVFrame* dst, float t) {
    float e = ease_out_quad(t);
    const float max_r = std::sqrt((g_out_w * 0.5f) * (g_out_w * 0.5f) + (g_out_h * 0.5f) * (g_out_h * 0.5f)) + 64.0f;
    const float r_cur = e * max_r, r0 = std::max(0.0f, r_cur - 56.0f), r1 = r_cur + 56.0f;
    const float r0_sq = r0 * r0, r1_sq = r1 * r1, inv_b = 1.0f / std::max(1.0f, r1_sq - r0_sq);
    auto proc = [&](const uint8_t* pa, const uint8_t* pb, uint8_t* pd, int ls, int w, int h, float sc) {
        const float cx = w * 0.5f, cy = h * 0.5f, sc2 = sc * sc;
        for (int y = 0; y < h; ++y) {
            float dy = y - cy, dy2 = dy * dy * sc2;
            const uint8_t* ra = pa + y * w, *rb = pb + y * w; uint8_t* rd = pd + y * ls;
            for (int x = 0; x < w; ++x) {
                float dx = x - cx, d2 = dy2 + dx * dx * sc2;
                if (d2 >= r1_sq) rd[x] = ra[x];
                else if (d2 <= r0_sq) rd[x] = rb[x];
                else { int wb = static_cast<int>(((r1_sq - d2) * inv_b) * 256.0f); rd[x] = static_cast<uint8_t>((ra[x] * (256 - wb) + rb[x] * wb + 128) >> 8); }
            }
        }
    };
    proc(a, b, dst->data[0], dst->linesize[0], g_out_w, g_out_h, 1.0f);
    proc(a + g_y_size, b + g_y_size, dst->data[1], dst->linesize[1], g_out_w / 2, g_out_h / 2, 2.0f);
    proc(a + g_y_size + g_uv_size, b + g_y_size + g_uv_size, dst->data[2], dst->linesize[2], g_out_w / 2, g_out_h / 2, 2.0f);
}

static void render_transition_frame(const std::string& ttype, const NormFrame& a, const NormFrame& b, AVFrame* dst, float t) {
    const uint8_t* pa = a.yuv->data(), *pb = b.yuv->data();
    if (ttype == "wipe_left") render_wipe_or_diag(pa, pb, dst, t, 0);
    else if (ttype == "wipe_right") render_wipe_or_diag(pa, pb, dst, t, 1);
    else if (ttype == "wipe_up") render_wipe_or_diag(pa, pb, dst, t, 2);
    else if (ttype == "wipe_down") render_wipe_or_diag(pa, pb, dst, t, 3);
    else if (ttype == "diag_wipe") render_wipe_or_diag(pa, pb, dst, t, 4);
    else if (ttype == "slide_left") render_slide_horiz(pa, pb, dst, t, true, false);
    else if (ttype == "slide_right") render_slide_horiz(pa, pb, dst, t, false, false);
    else if (ttype == "whip_left") render_slide_horiz(pa, pb, dst, t, true, true);
    else if (ttype == "whip_right") render_slide_horiz(pa, pb, dst, t, false, true);
    else if (ttype == "slide_up") render_slide_vert(pa, pb, dst, t, true);
    else if (ttype == "slide_down") render_slide_vert(pa, pb, dst, t, false);
    else if (ttype == "zoom_punch") render_zoom_punch(pa, pb, dst, t);
    else if (ttype == "circle_open") render_circle_open(pa, pb, dst, t);
    else if (ttype == "flash_white") {
        if (t < 0.5f) blend_solid_yuv(pa, dst, 235, 128, 128, std::clamp(static_cast<int>(std::lround((t * 2.0f) * 245.0f)), 0, 245));
        else blend_solid_yuv(pb, dst, 235, 128, 128, std::clamp(static_cast<int>(std::lround(((1.0f - t) * 2.0f) * 245.0f)), 0, 245));
    } else if (ttype == "dip_black") {
        if (t < 0.5f) blend_solid_yuv(pa, dst, 16, 128, 128, std::clamp(static_cast<int>(std::lround((t * 2.0f) * 256.0f)), 0, 256));
        else blend_solid_yuv(pb, dst, 16, 128, 128, std::clamp(static_cast<int>(std::lround(((1.0f - t) * 2.0f) * 256.0f)), 0, 256));
    } else {
        blend_yuv_to_avframe(pa, pb, dst, std::clamp(static_cast<int>(std::lround(ease_in_out_cubic(t) * 256.0f)), 1, 255));
    }
}

class ClipStreamer {
public:
    ClipStreamer(std::string path, double trim_start, double trim_end)
        : path_(std::move(path)), trim_start_(trim_start), trim_end_(trim_end) {
        worker_ = std::thread(&ClipStreamer::run, this);
    }
    ~ClipStreamer() {
        stop_ = true; cv_space_.notify_all(); cv_data_.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    bool pop(NormFrame& out) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_data_.wait(lk, [&] { return !queue_.empty() || done_ || stop_.load(); });
        if (queue_.empty()) return false;
        out = std::move(queue_.front()); queue_.pop_front();
        cv_space_.notify_one();
        return true;
    }
private:
    std::string path_; double trim_start_, trim_end_;
    std::thread worker_; std::mutex mtx_;
    std::condition_variable cv_data_, cv_space_;
    std::deque<NormFrame> queue_;
    bool done_ = false; std::atomic<bool> stop_{false};
    static constexpr size_t MAX_QUEUE = 32;

    void push_frame(NormFrame&& nf) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_space_.wait(lk, [&] { return queue_.size() < MAX_QUEUE || stop_.load(); });
        if (stop_) return;
        queue_.push_back(std::move(nf));
        cv_data_.notify_one();
    }

    void run() {
        AVFormatContext* fmt = nullptr; AVCodecContext* v_dec = nullptr; SwsContext* sws = nullptr;
        AVPacket* pkt = av_packet_alloc(); AVFrame* raw = av_frame_alloc(); AVFrame* scaled = av_frame_alloc();
        int lw = -1, lh = -1, lf = -1, cl = 0, cr = 0, ct = 0, cb = 0, lcl = 0, lcr = 0, lct = 0, lcb = 0;
        int sw = g_out_w, sh = g_out_h, ox = 0, oy = 0;
        bool borders_ok = false;

        auto cleanup = [&]() {
            if (sws) sws_freeContext(sws);
            if (v_dec) avcodec_free_context(&v_dec);
            if (fmt) avformat_close_input(&fmt);
            av_frame_free(&scaled); av_frame_free(&raw); av_packet_free(&pkt);
            std::lock_guard<std::mutex> lk(mtx_); done_ = true; cv_data_.notify_all();
        };

        if (avformat_open_input(&fmt, path_.c_str(), nullptr, nullptr) < 0) { cleanup(); return; }
        if (avformat_find_stream_info(fmt, nullptr) < 0) { cleanup(); return; }
        int v_idx = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (v_idx < 0) { cleanup(); return; }
        const AVCodec* vc = avcodec_find_decoder(fmt->streams[v_idx]->codecpar->codec_id);
        if (!vc) { cleanup(); return; }
        v_dec = avcodec_alloc_context3(vc);
        avcodec_parameters_to_context(v_dec, fmt->streams[v_idx]->codecpar);
        v_dec->thread_count = 0; v_dec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
        if (avcodec_open2(v_dec, vc, nullptr) < 0) { cleanup(); return; }

        AVRational v_tb = fmt->streams[v_idx]->time_base, avg_fr = av_guess_frame_rate(fmt, fmt->streams[v_idx], nullptr);
        double def_dur = (avg_fr.num > 0 && avg_fr.den > 0) ? (1.0 / av_q2d(avg_fr)) : (1.0 / g_out_fps);
        if (trim_start_ > 0.25) {
            av_seek_frame(fmt, v_idx, static_cast<int64_t>((trim_start_ - 0.15) / av_q2d(v_tb)), AVSEEK_FLAG_BACKWARD);
            avcodec_flush_buffers(v_dec);
        }

        auto norm_fn = [&](AVFrame* f) -> std::shared_ptr<std::vector<uint8_t>> {
            auto buf = BufferPool::instance().acquire(); uint8_t* dst = buf->data();
            if (!borders_ok && f->format == AV_PIX_FMT_YUV420P) borders_ok = detect_black_borders(f->data[0], f->linesize[0], f->width, f->height, cl, cr, ct, cb);
            int cw = f->width - cl - cr, ch = f->height - ct - cb;
            if (cw <= 16 || ch <= 16) { cw = f->width; ch = f->height; cl = cr = ct = cb = 0; }

            if (cw == g_out_w && ch == g_out_h && f->format == AV_PIX_FMT_YUV420P && cl == 0 && ct == 0) {
                for (int y = 0; y < g_out_h; ++y) std::memcpy(dst + y * g_out_w, f->data[0] + y * f->linesize[0], g_out_w);
                const int uvw = g_out_w / 2, uvh = g_out_h / 2;
                uint8_t* du = dst + g_y_size, *dv = du + g_uv_size;
                for (int y = 0; y < uvh; ++y) { std::memcpy(du + y * uvw, f->data[1] + y * f->linesize[1], uvw); std::memcpy(dv + y * uvw, f->data[2] + y * f->linesize[2], uvw); }
                return buf;
            }
            if (f->width != lw || f->height != lh || f->format != lf || cl != lcl || cr != lcr || ct != lct || cb != lcb) {
                if (sws) sws_freeContext(sws);
                double scale = std::max(static_cast<double>(g_out_w) / cw, static_cast<double>(g_out_h) / ch);
                sw = std::max(g_out_w, (static_cast<int>(std::round(cw * scale)) + 1) & ~1);
                sh = std::max(g_out_h, (static_cast<int>(std::round(ch * scale)) + 1) & ~1);
                ox = ((sw - g_out_w) / 2) & ~1; oy = ((sh - g_out_h) / 2) & ~1;
                sws = sws_getContext(cw, ch, static_cast<AVPixelFormat>(f->format), sw, sh, AV_PIX_FMT_YUV420P, SWS_BILINEAR, nullptr, nullptr, nullptr);
                av_frame_unref(scaled); scaled->format = AV_PIX_FMT_YUV420P; scaled->width = sw; scaled->height = sh;
                av_frame_get_buffer(scaled, 32);
                lw = f->width; lh = f->height; lf = f->format; lcl = cl; lcr = cr; lct = ct; lcb = cb;
            }
            if (sws) {
                const uint8_t* slices[3] = { f->data[0] + ct * f->linesize[0] + cl, f->data[1] + (ct / 2) * f->linesize[1] + (cl / 2), f->data[2] + (ct / 2) * f->linesize[2] + (cl / 2) };
                sws_scale(sws, slices, f->linesize, 0, ch, scaled->data, scaled->linesize);
                for (int y = 0; y < g_out_h; ++y) std::memcpy(dst + y * g_out_w, scaled->data[0] + (oy + y) * scaled->linesize[0] + ox, g_out_w);
                const int uvw = g_out_w / 2, uvh = g_out_h / 2, uox = ox / 2, uoy = oy / 2;
                uint8_t* du = dst + g_y_size, *dv = du + g_uv_size;
                for (int y = 0; y < uvh; ++y) {
                    std::memcpy(du + y * uvw, scaled->data[1] + (uoy + y) * scaled->linesize[1] + uox, uvw);
                    std::memcpy(dv + y * uvw, scaled->data[2] + (uoy + y) * scaled->linesize[2] + uox, uvw);
                }
            }
            return buf;
        };

        double accum = 0.0; int64_t out_i = 0; bool ended = false;
        auto emit = [&](AVFrame* f) -> bool {
            int64_t ts = f->best_effort_timestamp;
            double pts_s = (ts != AV_NOPTS_VALUE) ? (ts * av_q2d(v_tb)) : accum;
            if (trim_start_ > 0.0 && pts_s < trim_start_ - 0.005) return true;
            if (trim_end_ > 0.0 && pts_s > trim_end_) { ended = true; return false; }
            double d = (f->duration > 0) ? (f->duration * av_q2d(v_tb)) : def_dur;
            if (d <= 0.001) d = def_dur;
            accum += d;
            int64_t tgt = std::max(out_i + 1, static_cast<int64_t>(std::lround(accum * g_out_fps)));
            auto norm = norm_fn(f);
            while (!stop_ && out_i < tgt) { push_frame(NormFrame{norm}); ++out_i; }
            return true;
        };

        while (!stop_ && !ended && av_read_frame(fmt, pkt) >= 0) {
            if (pkt->stream_index == v_idx) {
                avcodec_send_packet(v_dec, pkt);
                while (!stop_ && !ended) {
                    int r = avcodec_receive_frame(v_dec, raw);
                    if (r == AVERROR(EAGAIN) || r == AVERROR_EOF || r < 0) break;
                    bool ok = emit(raw); av_frame_unref(raw);
                    if (!ok) break;
                }
            }
            av_packet_unref(pkt);
        }
        if (!ended && !stop_) {
            avcodec_send_packet(v_dec, nullptr);
            while (!stop_ && !ended) {
                int r = avcodec_receive_frame(v_dec, raw);
                if (r == AVERROR(EAGAIN) || r == AVERROR_EOF || r < 0) break;
                bool ok = emit(raw); av_frame_unref(raw);
                if (!ok) break;
            }
        }
        cleanup();
    }
};

struct MuxEncoder {
    AVFormatContext* fmt = nullptr; AVCodecContext* v_enc = nullptr; AVStream* v_st = nullptr;
    AVFrame* v_frame = nullptr; AVPacket* pkt = nullptr; int64_t v_pts = 0; std::string encoder_name;

    bool open(const std::string& out_path, int64_t bitrate) {
        if (avformat_alloc_output_context2(&fmt, nullptr, nullptr, out_path.c_str()) < 0 || !fmt) return false;
        auto try_open = [&](const AVCodec* c, bool is_vt) -> bool {
            if (!c) return false;
            v_enc = avcodec_alloc_context3(c);
            v_enc->width = g_out_w; v_enc->height = g_out_h; v_enc->time_base = AVRational{1, g_out_fps};
            v_enc->framerate = AVRational{g_out_fps, 1}; v_enc->pix_fmt = AV_PIX_FMT_YUV420P;
            v_enc->gop_size = g_out_fps * 2; v_enc->bit_rate = bitrate;
            if (fmt->oformat->flags & AVFMT_GLOBALHEADER) v_enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            if (is_vt) { av_opt_set(v_enc->priv_data, "allow_sw", "1", 0); av_opt_set(v_enc->priv_data, "realtime", "0", 0); }
            else { av_opt_set(v_enc->priv_data, "preset", "ultrafast", 0); av_opt_set(v_enc->priv_data, "crf", "19", 0); }
            if (avcodec_open2(v_enc, c, nullptr) < 0) { avcodec_free_context(&v_enc); return false; }
            encoder_name = c->name; return true;
        };
        if (!try_open(avcodec_find_encoder_by_name("h264_videotoolbox"), true))
            if (!try_open(avcodec_find_encoder_by_name("libx264"), false)) return false;

        v_st = avformat_new_stream(fmt, nullptr); if (!v_st) return false;
        v_st->time_base = v_enc->time_base; avcodec_parameters_from_context(v_st->codecpar, v_enc);
        if (!(fmt->oformat->flags & AVFMT_NOFILE) && avio_open(&fmt->pb, out_path.c_str(), AVIO_FLAG_WRITE) < 0) return false;
        AVDictionary* opts = nullptr; av_dict_set(&opts, "movflags", "+faststart", 0);
        int hdr = avformat_write_header(fmt, &opts); av_dict_free(&opts);
        if (hdr < 0) return false;
        v_frame = av_frame_alloc(); v_frame->format = AV_PIX_FMT_YUV420P; v_frame->width = g_out_w; v_frame->height = g_out_h;
        av_frame_get_buffer(v_frame, 32); pkt = av_packet_alloc();
        return true;
    }
    void drain_packets() {
        while (avcodec_receive_packet(v_enc, pkt) == 0) {
            av_packet_rescale_ts(pkt, v_enc->time_base, v_st->time_base); pkt->stream_index = v_st->index;
            av_interleaved_write_frame(fmt, pkt); av_packet_unref(pkt);
        }
    }
    void write_direct(const NormFrame& nf, int fade_in = 0, int fade_out_rem = -1, int fade_out_tot = 0) {
        av_frame_make_writable(v_frame);
        if (fade_in > 0 && v_pts < fade_in) {
            blend_solid_yuv(nf.yuv->data(), v_frame, 16, 128, 128, 256 - std::clamp(static_cast<int>((v_pts * 256) / fade_in), 0, 256));
        } else if (fade_out_rem >= 0 && fade_out_tot > 0 && fade_out_rem <= fade_out_tot) {
            int denom = std::max(1, fade_out_tot - 1);
            blend_solid_yuv(nf.yuv->data(), v_frame, 16, 128, 128, 256 - std::clamp(static_cast<int>(((fade_out_rem - 1) * 256) / denom), 0, 256));
        } else {
            copy_yuv_to_avframe(nf.yuv->data(), v_frame);
        }
        v_frame->pts = v_pts++; avcodec_send_frame(v_enc, v_frame); drain_packets();
    }
    void write_transition(const std::string& ttype, const NormFrame& a, const NormFrame& b, float t) {
        av_frame_make_writable(v_frame); render_transition_frame(ttype, a, b, v_frame, t);
        v_frame->pts = v_pts++; avcodec_send_frame(v_enc, v_frame); drain_packets();
    }
    void close() {
        if (!fmt) return;
        avcodec_send_frame(v_enc, nullptr); drain_packets(); av_write_trailer(fmt);
        if (!(fmt->oformat->flags & AVFMT_NOFILE) && fmt->pb) avio_closep(&fmt->pb);
        avcodec_free_context(&v_enc); avformat_free_context(fmt); fmt = nullptr;
        av_frame_free(&v_frame); av_packet_free(&pkt);
    }
    ~MuxEncoder() { close(); }
};

static std::vector<EdlEntry> load_edl(const std::string& edl_path) {
    std::vector<EdlEntry> entries; std::ifstream ifs(edl_path); std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cols; std::stringstream ss(line); std::string item;
        while (std::getline(ss, item, '\t')) cols.push_back(item);
        if (cols.size() >= 5) entries.push_back({cols[0], std::stod(cols[1]), std::stod(cols[2]), cols[3], std::stod(cols[4])});
    }
    return entries;
}

int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);
    std::string edl_file, out_file; int64_t bitrate = 10000000; double fade_io_sec = 0.0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--edl" && i + 1 < argc) edl_file = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_file = argv[++i];
        else if (arg == "--width" && i + 1 < argc) g_out_w = std::stoi(argv[++i]);
        else if (arg == "--height" && i + 1 < argc) g_out_h = std::stoi(argv[++i]);
        else if (arg == "--fps" && i + 1 < argc) g_out_fps = std::stoi(argv[++i]);
        else if (arg == "--bitrate" && i + 1 < argc) bitrate = std::stoll(argv[++i]);
        else if (arg == "--fade-io" && i + 1 < argc) fade_io_sec = std::stod(argv[++i]);
    }
    g_out_w = std::max(64, g_out_w & ~1); g_out_h = std::max(64, g_out_h & ~1); g_out_fps = std::clamp(g_out_fps, 24, 120);
    g_y_size = static_cast<size_t>(g_out_w) * g_out_h; g_uv_size = static_cast<size_t>(g_out_w / 2) * (g_out_h / 2); g_yuv_size = g_y_size + 2 * g_uv_size;

    if (edl_file.empty() || out_file.empty()) return 1;
    auto entries = load_edl(edl_file); if (entries.empty()) return 1;
    MuxEncoder enc; if (!enc.open(out_file, bitrate)) return 2;

    const int fade_io_frames = fade_io_sec > 0.05 ? std::max(1, static_cast<int>(std::lround(fade_io_sec * g_out_fps))) : 0;
    std::cout << "ENGINE_READY|" << enc.encoder_name << "|" << g_out_w << "x" << g_out_h << "@" << g_out_fps << "|" << entries.size() << "\n" << std::flush;

    auto t0 = std::chrono::steady_clock::now();
    std::deque<NormFrame> tail_buf;
    auto cur = std::make_unique<ClipStreamer>(entries[0].path, entries[0].trim_start, entries[0].trim_end);
    auto nxt = (entries.size() > 1) ? std::make_unique<ClipStreamer>(entries[1].path, entries[1].trim_start, entries[1].trim_end) : nullptr;

    for (size_t idx = 0; idx < entries.size(); ++idx) {
        bool has_next = (idx + 1 < entries.size());
        int fade_frames = (has_next && entries[idx].trans_type != "cut" && entries[idx].trans_dur > 0.05)
            ? std::max(2, static_cast<int>(std::lround(entries[idx].trans_dur * g_out_fps))) : 0;
        NormFrame nf;
        while (cur->pop(nf)) {
            if ((has_next && fade_frames > 0) || (!has_next && fade_io_frames > 0)) {
                int cap = has_next ? fade_frames : fade_io_frames;
                tail_buf.push_back(std::move(nf));
                if (static_cast<int>(tail_buf.size()) > cap) { enc.write_direct(tail_buf.front(), fade_io_frames); tail_buf.pop_front(); }
            } else {
                while (!tail_buf.empty()) { enc.write_direct(tail_buf.front(), fade_io_frames); tail_buf.pop_front(); }
                enc.write_direct(nf, fade_io_frames);
            }
        }
        if (has_next && fade_frames > 0) {
            std::vector<NormFrame> head; head.reserve(fade_frames);
            while (static_cast<int>(head.size()) < fade_frames && nxt->pop(nf)) head.push_back(std::move(nf));
            if (!head.empty()) {
                int m = static_cast<int>(std::min(tail_buf.size(), head.size()));
                while (static_cast<int>(tail_buf.size()) > m) { enc.write_direct(tail_buf.front(), fade_io_frames); tail_buf.pop_front(); }
                for (int k = 0; k < m; ++k) { enc.write_transition(entries[idx].trans_type, tail_buf.front(), head[k], static_cast<float>(k + 1) / static_cast<float>(m + 1)); tail_buf.pop_front(); }
                for (size_t k = static_cast<size_t>(m); k < head.size(); ++k) enc.write_direct(head[k], fade_io_frames);
            }
        }
        if (has_next) {
            cur = std::move(nxt);
            nxt = (idx + 2 < entries.size()) ? std::make_unique<ClipStreamer>(entries[idx + 2].path, entries[idx + 2].trim_start, entries[idx + 2].trim_end) : nullptr;
        }
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "PROGRESS|" << (idx + 1) << "|" << entries.size() << "|" << enc.v_pts << "|" << static_cast<int>(el > 0.01 ? enc.v_pts / el : 0.0) << "|" << entries[idx].trans_type << "\n" << std::flush;
    }
    int rem = static_cast<int>(tail_buf.size());
    while (!tail_buf.empty()) { enc.write_direct(tail_buf.front(), fade_io_frames, rem, fade_io_frames); tail_buf.pop_front(); --rem; }
    enc.close();
    return 0;
}
"""


def _detect_ffmpeg_build_flags() -> list[str] | None:
    env = os.environ.copy()
    pc_extra = "/opt/homebrew/lib/pkgconfig:/opt/homebrew/opt/ffmpeg/lib/pkgconfig:/usr/local/lib/pkgconfig"
    env["PKG_CONFIG_PATH"] = f"{pc_extra}:{env.get('PKG_CONFIG_PATH', '')}".strip(":")
    if shutil.which("pkg-config"):
        res = subprocess.run(["pkg-config", "--cflags", "--libs", "libavformat", "libavcodec", "libavutil", "libswscale"], capture_output=True, text=True, env=env)
        if res.returncode == 0 and res.stdout.strip():
            flags = res.stdout.strip().split()
            for f in list(flags):
                if f.startswith("-L"):
                    flags.append(f"-Wl,-rpath,{f[2:]}")
            return flags
    cands = []
    if shutil.which("brew"):
        r = subprocess.run(["brew", "--prefix", "ffmpeg"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            cands.append(Path(r.stdout.strip()))
    cands.extend([Path("/opt/homebrew/opt/ffmpeg"), Path("/opt/homebrew"), Path("/usr/local/opt/ffmpeg"), Path("/usr/local")])
    for prefix in cands:
        inc, lib = prefix / "include", prefix / "lib"
        if (inc / "libavformat" / "avformat.h").exists() and lib.exists():
            return [f"-I{inc}", f"-L{lib}", f"-Wl,-rpath,{lib}", "-lavformat", "-lavcodec", "-lavutil", "-lswscale"]
    return None


def _get_cpp_compiler_binary() -> Path | None:
    cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if not cxx:
        return None
    src_hash = hashlib.sha256(_CPP_COMPILER_SOURCE.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "sports_miner"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / f"edl_compiler_{src_hash}"
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        return bin_path
    flags = _detect_ffmpeg_build_flags()
    if not flags:
        return None
    cpp_path = cache_dir / f"edl_compiler_{src_hash}.cpp"
    cpp_path.write_text(_CPP_COMPILER_SOURCE, encoding="utf-8")
    print("  -> Building native C++ Multi-Transition Engine (NEON SIMD, VideoToolbox GPU)...")
    res = subprocess.run([cxx, "-O3", "-std=c++17", "-pthread", str(cpp_path), "-o", str(bin_path)] + flags, capture_output=True, text=True)
    if res.returncode != 0 or not bin_path.exists():
        print(f"  -> [WARN] C++ build skipped ({res.stderr.strip()[:180]}). Falling back to FFmpeg CLI.")
        return None
    return bin_path


# ==========================================
# PHASE 5C: FFMPEG CLI FALLBACK (SUPPORTS EDL + AUDIO)
# ==========================================
def _probe_stream_meta(path: Path) -> tuple[float, bool]:
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)], capture_output=True, text=True, encoding="utf-8")
    try:
        data = json.loads(res.stdout)
        return float(data["format"]["duration"]), any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    except Exception:
        return 0.0, False


def _build_ffmpeg_edl_script(
    chunk: list[dict], width: int, height: int, fps: int, tmp_dir: Path, batch_idx: int, keep_audio: bool, apply_fade_io: bool,
) -> tuple[Path, float]:
    n = len(chunk)
    lines: list[str] = []
    for i, item in enumerate(chunk):
        tf = f"trim=start={item['trim_start']:.3f}:end={item['trim_end']:.3f},setpts=PTS-STARTPTS," if (item["trim_start"] >= 0 and item["trim_end"] > item["trim_start"]) else ""
        lines.append(f"[{i}:v]{tf}scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p,settb=AVTB[v{i}]")
        if keep_audio:
            atf = f"atrim=start={item['trim_start']:.3f}:end={item['trim_end']:.3f},asetpts=PTS-STARTPTS," if tf else ""
            if item.get("has_audio"):
                lines.append(f"[{i}:a]{atf}aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a{i}]")
            else:
                lines.append(f"anullsrc=r=48000:cl=stereo:d={max(0.2, float(item['play_dur'])):.3f}[a{i}]")

    cur_v, cur_a, total_len = "v0", "a0", float(chunk[0]["play_dur"])
    for i in range(1, n):
        prev_item = chunk[i - 1]
        dur_i = float(chunk[i]["play_dur"])
        t_dur, t_name = float(prev_item.get("trans_dur", 0.0)), prev_item.get("trans_type", "fade")
        xf_name = FFMPEG_XFADE_MAP.get(t_name, "fade")
        if t_name == "cut" or t_dur < 0.06:
            t_dur, xf_name = 0.04, "fade"
        t_dur = min(t_dur, 0.45 * min(total_len, dur_i))
        offset = max(0.05, total_len - t_dur)
        out_v = ("vpre" if apply_fade_io else "vout") if i == n - 1 else f"vx{i}"
        lines.append(f"[{cur_v}][v{i}]xfade=transition={xf_name}:duration={t_dur:.3f}:offset={offset:.3f}[{out_v}]")
        cur_v = out_v
        if keep_audio:
            out_a = ("apre" if apply_fade_io else "aout") if i == n - 1 else f"ax{i}"
            lines.append(f"[{cur_a}][a{i}]acrossfade=d={t_dur:.3f}:c1=tri:c2=tri[{out_a}]")
            cur_a = out_a
        total_len = offset + dur_i

    if n == 1 and apply_fade_io:
        lines.append(f"[{cur_v}]null[vpre]")
        cur_v = "vpre"
        if keep_audio:
            lines.append(f"[{cur_a}]anull[apre]")
            cur_a = "apre"

    if apply_fade_io:
        fi, fo = min(0.55, total_len * 0.15), min(0.75, total_len * 0.15)
        fst = max(0.1, total_len - fo)
        lines.append(f"[{cur_v}]fade=t=in:st=0:d={fi:.3f},fade=t=out:st={fst:.3f}:d={fo:.3f}[vout]")
        if keep_audio:
            lines.append(f"[{cur_a}]afade=t=in:st=0:d={fi:.3f},afade=t=out:st={fst:.3f}:d={fo:.3f}[aout]")

    script_path = tmp_dir / f"edl_batch_{batch_idx:03d}.filter"
    script_path.write_text(";\n".join(lines), encoding="utf-8")
    return script_path, total_len


def _render_ffmpeg_batch(
    chunk: list[dict], out_path: Path, width: int, height: int, fps: int, tmp_dir: Path,
    batch_idx: int, encoder_flags: list[str], keep_audio: bool, is_final: bool,
    apply_fade_io: bool, ui: ProgressUI | None = None, slot_id: str = "FF",
) -> tuple[Path, float, bool]:
    filter_script, est_dur = _build_ffmpeg_edl_script(chunk, width, height, fps, tmp_dir, batch_idx, keep_audio, apply_fade_io)
    cmd = ["ffmpeg", "-y", "-v", "error", "-progress", "pipe:1"]
    for item in chunk:
        cmd.extend(["-i", str(item["path"])])
    cmd.extend(["-filter_complex_script", str(filter_script), "-map", "[vout]"])
    cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"] if keep_audio else ["-an"])
    cmd.extend(encoder_flags)
    if is_final:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_path))

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        if ui and line.startswith("out_time_us="):
            try:
                sec = int(line.split("=", 1)[1].strip()) / 1_000_000.0
                pct = min(99.9, (sec / max(0.1, est_dur)) * 100.0)
                ui.set_worker(slot_id, f"batch {batch_idx + 1} [{make_mini_bar(pct)}] {pct:5.1f}% ({sec:.1f}/{est_dur:.1f}s)")
            except ValueError:
                pass
    _, err = proc.communicate()
    if ui:
        ui.set_worker(slot_id, None)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        msg = f"     [RENDER ERR] {out_path.name}: {err[-260:]}"
        ui.log(msg) if ui else print(msg)
        return out_path, 0.0, False
    dur, _ = _probe_stream_meta(out_path)
    return out_path, dur, True


def compile_video(
    records: list[dict], compiled_dir: Path, subject: str, *,
    width: int, height: int, fps: int, bitrate: int, base_fade_dur: float,
    max_clips: int | None, target_duration: float | None, pacing: str,
    short_ratio: float, min_short_dur: float, max_short_dur: float, max_clip_dur: float,
    transition_style: str, explicit_transitions: list[str] | None, fade_in_out: bool,
    keep_audio: bool, seed: int | None,
):
    if not records:
        print("\n[PHASE 5] No good clips available to compile.")
        return

    edl = build_compilation_plan(
        records, max_clips=max_clips, target_duration=target_duration, pacing=pacing,
        short_ratio=short_ratio, min_short_dur=min_short_dur, max_short_dur=max_short_dur,
        max_clip_dur=max_clip_dur, transition_style=transition_style,
        explicit_transitions=explicit_transitions, base_fade_dur=base_fade_dur, seed=seed,
    )
    if not edl:
        print("\n[PHASE 5] Empty compilation plan.")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    final_out = compiled_dir / f"{slugify_title(subject, 24).lower()}_compilation_{len(edl)}clips_{timestamp}.mp4"
    short_cnt = sum(1 for x in edl if x["is_short"])
    trans_counts: dict[str, int] = {}
    for x in edl[:-1]:
        trans_counts[x["trans_type"]] = trans_counts.get(x["trans_type"], 0) + 1
    top_trans = ", ".join(f"{k}:{v}" for k, v in sorted(trans_counts.items(), key=lambda kv: -kv[1])[:6])

    print(f"\n[PHASE 5] Compiling {len(edl)} clips ({short_cnt} light short, {len(edl) - short_cnt} medium/long) | {width}x{height}@{fps} | pacing={pacing} | style={transition_style}")
    if top_trans:
        print(f"  -> Transition mix: {top_trans}")

    t0 = time.time()
    cpp_bin = None if keep_audio else _get_cpp_compiler_binary()
    if cpp_bin:
        edl_file = compiled_dir / f"_tmp_edl_{timestamp}.tsv"
        try:
            edl_file.write_text("\n".join(f"{Path(x['path']).resolve()}\t{x['trim_start']:.3f}\t{x['trim_end']:.3f}\t{x['trans_type']}\t{x['trans_dur']:.3f}" for x in edl) + "\n", encoding="utf-8")
            cmd = [str(cpp_bin), "--edl", str(edl_file), "--out", str(final_out), "--width", str(width), "--height", str(height), "--fps", str(fps), "--bitrate", str(bitrate), "--fade-io", "0.60" if fade_in_out else "0.0"]
            with ProgressUI("Phase 5 Render (C++)", total=len(edl), unit="clips") as ui:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", bufsize=1)
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if line.startswith("ENGINE_READY|"):
                        _, enc_name, res_txt, _ = line.split("|", 3)
                        ui.log(f"  -> Native C++ Engine active: {enc_name} @ {res_txt}")
                    elif line.startswith("PROGRESS|"):
                        parts = line.split("|")
                        if len(parts) >= 6:
                            ui.update(completed=int(parts[1]), extra=f"{int(parts[4])} fps | {int(parts[3]) / fps:.1f}s | {parts[5]}")
                    elif line:
                        ui.log(f"  {line}")
                rc = proc.wait()
            if rc == 0 and final_out.exists() and final_out.stat().st_size > 0:
                elapsed = time.time() - t0
                final_dur, _ = _probe_stream_meta(final_out)
                print(f"\n[DONE IN {elapsed:.1f}s!] Compilation ready ({final_dur/60:.1f} min / {final_dur:.1f}s):\n       -> {final_out.resolve()}")
                return
            print("  -> [WARN] C++ compiler exited abnormally; falling back to FFmpeg CLI...")
        finally:
            edl_file.unlink(missing_ok=True)

    encoder_flags, encoder_desc = get_fast_encoder_flags(bitrate)
    print(f"  -> FFmpeg Renderer: {encoder_desc}" + (" (+ AAC audio crossfades)" if keep_audio else " (video-only)"))
    tmp_dir = compiled_dir / f"_tmp_build_{timestamp}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        current_items = [dict(x) for x in edl]
        if keep_audio:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(_probe_stream_meta, Path(item["path"])): item for item in current_items}
                for fut in as_completed(futs):
                    _, futs[fut]["has_audio"] = fut.result()

        level = 0
        while len(current_items) > 1 or (level == 0 and len(current_items) == 1):
            chunks = [current_items[i : i + XFADE_BATCH_SIZE] for i in range(0, len(current_items), XFADE_BATCH_SIZE)]
            is_last_level = len(chunks) == 1
            next_items: list[dict | None] = [None] * len(chunks)
            with ProgressUI(f"Phase 5 Render L{level}", total=len(chunks), unit="batches", max_workers_shown=3) as ui:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_to_idx = {}
                    for idx, chunk in enumerate(chunks):
                        if len(chunk) == 1 and not is_last_level:
                            next_items[idx] = chunk[0]
                            ui.update(advance=1)
                            continue
                        target = final_out if is_last_level else (tmp_dir / f"chunk_L{level}_B{idx:03d}.mp4")
                        fut = pool.submit(_render_ffmpeg_batch, chunk, target, width, height, fps, tmp_dir, idx, encoder_flags, keep_audio, is_last_level, (is_last_level and fade_in_out), ui, f"FF-{idx % 3 + 1}")
                        fut_to_idx[fut] = (idx, chunk[-1])
                    for fut in as_completed(fut_to_idx):
                        idx, tail_meta = fut_to_idx[fut]
                        p, dur, ok = fut.result()
                        if ok:
                            next_items[idx] = {"path": str(p), "trim_start": -1.0, "trim_end": -1.0, "play_dur": dur, "has_audio": keep_audio,
                                               "trans_type": tail_meta.get("trans_type", "fade"), "trans_dur": tail_meta.get("trans_dur", base_fade_dur)}
                        ui.update(advance=1)
            current_items = [item for item in next_items if item is not None]
            if is_last_level:
                break
            level += 1

        elapsed = time.time() - t0
        final_dur, _ = _probe_stream_meta(final_out)
        print(f"\n[DONE IN {elapsed:.1f}s!] Compilation ready ({final_dur/60:.1f} min / {final_dur:.1f}s):\n       -> {final_out.resolve()}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ==========================================
# CLI ENTRYPOINT
# ==========================================
def parse_args() -> argparse.Namespace:
    default_workers = min(6, max(2, (os.cpu_count() or 4) // 2))
    parser = argparse.ArgumentParser(description="General-Purpose Sports & Highlight Clip Miner, Pacing Sequencer & Multi-Transition Compiler")
    parser.add_argument("--subject", "--player", dest="subject", default=None, help="Athlete, team, league, or highlight topic")
    parser.add_argument("--sport", default="auto", help="Sport preset: auto, football/soccer, nba, nfl, nhl, mlb, ufc, f1, tennis, generic")
    parser.add_argument("--project", default=None, help="Project folder inside clip_db/ (defaults to slugified subject)")
    parser.add_argument("--clips-dir", type=Path, default=None, help="Explicit workspace directory override")
    parser.add_argument("-q", "--query", action="append", default=[], help="Custom YouTube search query (repeatable)")
    parser.add_argument("--short-query", action="append", default=[], help="Explicit Phase 1 short-clip search query (repeatable)")
    parser.add_argument("--comp-query", action="append", default=[], help="Explicit Phase 2 compilation/heatmap query (repeatable)")
    parser.add_argument("--url", "--urls", dest="url", action="append", default=[], help="Direct YouTube video, playlist, or channel URL (repeatable)")
    parser.add_argument("--config", "--queries-file", dest="config", type=Path, default=None, help="Path to .json config/queries file")
    parser.add_argument("--init-config", type=Path, default=None, help="Write a starter .json config file and exit")

    parser.add_argument("--slice-only", action="store_true", help="Skip downloads; run scene-cut + filter + compile")
    parser.add_argument("--post-only", action="store_true", help="Skip downloads & slicing; run filter + compile")
    parser.add_argument("--compile-only", action="store_true", help="Only sequence & render 4_curated_clips/")
    parser.add_argument("--no-compile", action="store_true", help="Skip Phase 5 final render")
    parser.add_argument("--recheck", action="store_true", help="Force full quality re-inspection of curated clips")

    parser.add_argument("--short-results", type=int, default=None, help=f"Results per short query (default: {SHORT_RESULTS_PER_QUERY})")
    parser.add_argument("--comp-results", type=int, default=None, help=f"Results per comp query (default: {COMP_RESULTS_PER_QUERY})")
    parser.add_argument("--max-playlist-items", type=int, default=None, help=f"Max items per playlist/URL (default: {MAX_PLAYLIST_ITEMS})")
    parser.add_argument("--skip-edge", type=float, default=None, help=f"Seconds skipped at start/end of raw videos (default: {SKIP_EDGE_SEC})")
    parser.add_argument("--min-raw-short", type=int, default=None, help="Min raw short video duration seconds (auto-computed from --skip-edge)")
    parser.add_argument("--max-raw-short", type=int, default=None, help=f"Max raw short video duration seconds (default: {MAX_RAW_SHORT_DUR})")
    parser.add_argument("--heatmap-threshold", type=float, default=None, help=f"Heatmap replay threshold 0-1 (default: {HEATMAP_THRESHOLD})")
    parser.add_argument("--max-peaks", type=int, default=None, help=f"Max heatmap peaks per video (default: {MAX_PEAKS_PER_COMP})")
    parser.add_argument("--fallback-sample-long", action="store_true", help="Sample interior windows if long video has no heatmap/chapters")

    parser.add_argument("--min-short-duration", type=float, default=None, help=f"Min seconds for light punch clips (default: {MIN_SHORT_CLIP_SEC})")
    parser.add_argument("--max-short-duration", type=float, default=None, help=f"Max seconds for light punch clips (default: {MAX_SHORT_CLIP_SEC})")
    parser.add_argument("--min-duration", type=float, default=None, help=f"Min seconds for standard/long clips (default: {MIN_SCENE_LEN_SEC})")
    parser.add_argument("--max-clip-duration", type=float, default=None, help=f"Max playback seconds per clip in final edit (default: {MAX_CLIP_DUR_SEC})")
    parser.add_argument("--short-ratio", type=float, default=None, help=f"Target mix fraction of light short clips (default: {SHORT_CLIP_RATIO})")
    parser.add_argument("--pacing", choices=["wave", "kinetic", "story", "random"], default=None, help="Clip pacing rhythm (default: wave)")

    parser.add_argument("--preset", choices=list(OUTPUT_PRESETS.keys()), default=None, help="Output preset: youtube, shorts, square, 4k")
    parser.add_argument("--width", type=int, default=None, help="Override output width")
    parser.add_argument("--height", type=int, default=None, help="Override output height")
    parser.add_argument("--fps", type=int, default=None, help="Override output fps")
    parser.add_argument("--bitrate", type=int, default=None, help="Target video bitrate in bps")
    parser.add_argument("--allow-vertical", action="store_true", default=None, help="Allow portrait/Shorts source videos")
    parser.add_argument("--transition-style", choices=list(TRANSITION_STYLES.keys()), default=None, help="Transition palette (default: pro-mix)")
    parser.add_argument("--transitions", default=None, help="Comma-separated transition list (e.g. whip_left,zoom_punch,flash_white,wipe_right,fade)")
    parser.add_argument("--crossfade", type=float, default=None, help=f"Base transition seconds (default: {CROSSFADE_SEC})")
    parser.add_argument("--no-fade-in-out", action="store_true", help="Disable fade-from-black start and fade-to-black end")
    parser.add_argument("--keep-audio", action="store_true", help="Preserve & crossfade source audio via FFmpeg")
    parser.add_argument("--target-duration", type=float, default=None, help="Target compilation length in seconds (e.g. 510 for 8.5 min)")
    parser.add_argument("--max-compile-clips", type=int, default=None, help="Max clips in compilation")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible edits")
    parser.add_argument("--dl-workers", type=int, default=4, help="Parallel yt-dlp workers (default: 4)")
    parser.add_argument("--scene-workers", type=int, default=default_workers, help=f"Parallel CPU workers (default: {default_workers})")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.init_config:
        write_example_config(args.init_config, args.subject or DEFAULT_SUBJECT, args.sport)
        return

    cfg = load_json_config(args.config)
    subject = args.subject or cfg.get("subject") or (args.query[0] if args.query else None) or ((cfg.get("queries") or [None])[0]) or DEFAULT_SUBJECT
    project = args.project or cfg.get("project") or slugify_title(subject, max_len=32).lower()
    preset_name = args.preset or cfg.get("preset") or "youtube"
    preset = OUTPUT_PRESETS.get(preset_name, OUTPUT_PRESETS["youtube"])

    width = args.width or cfg.get("width") or preset["width"]
    height = args.height or cfg.get("height") or preset["height"]
    fps = args.fps or cfg.get("fps") or preset["fps"]
    bitrate = args.bitrate or cfg.get("bitrate") or preset["bitrate"]
    allow_vertical = bool(args.allow_vertical if args.allow_vertical is not None else cfg.get("allow_vertical", preset["allow_vertical"]))

    short_results = args.short_results or int(cfg.get("short_results_per_query", SHORT_RESULTS_PER_QUERY))
    comp_results = args.comp_results or int(cfg.get("comp_results_per_query", COMP_RESULTS_PER_QUERY))
    max_playlist_items = args.max_playlist_items or int(cfg.get("max_playlist_items", MAX_PLAYLIST_ITEMS))
    skip_edge = args.skip_edge if args.skip_edge is not None else float(cfg.get("skip_edge", SKIP_EDGE_SEC))
    heatmap_threshold = args.heatmap_threshold if args.heatmap_threshold is not None else float(cfg.get("heatmap_threshold", HEATMAP_THRESHOLD))
    max_peaks = args.max_peaks or int(cfg.get("max_peaks_per_comp", MAX_PEAKS_PER_COMP))

    min_short_dur = args.min_short_duration if args.min_short_duration is not None else float(cfg.get("min_short_duration", MIN_SHORT_CLIP_SEC))
    max_short_dur = args.max_short_duration if args.max_short_duration is not None else float(cfg.get("max_short_duration", MAX_SHORT_CLIP_SEC))
    min_long_dur = args.min_duration if args.min_duration is not None else float(cfg.get("min_duration", MIN_SCENE_LEN_SEC))
    max_clip_dur = args.max_clip_duration if args.max_clip_duration is not None else float(cfg.get("max_clip_duration", MAX_CLIP_DUR_SEC))
    short_ratio = args.short_ratio if args.short_ratio is not None else float(cfg.get("short_ratio", SHORT_CLIP_RATIO))
    pacing = args.pacing or cfg.get("pacing") or "wave"

    min_raw_dur = args.min_raw_short or int(cfg.get("min_raw_short", max(18, int(round(skip_edge * 2 + min_long_dur + 4)))))
    max_raw_dur = args.max_raw_short or int(cfg.get("max_raw_short", MAX_RAW_SHORT_DUR))

    transition_style = args.transition_style or cfg.get("transition_style") or "pro-mix"
    explicit_transitions = None
    raw_trans = args.transitions or cfg.get("transitions")
    if isinstance(raw_trans, str) and raw_trans.strip():
        explicit_transitions = [t.strip() for t in raw_trans.split(",") if t.strip()]
    elif isinstance(raw_trans, list) and raw_trans:
        explicit_transitions = [str(t).strip() for t in raw_trans if str(t).strip()]

    base_fade_dur = args.crossfade if args.crossfade is not None else float(cfg.get("crossfade", CROSSFADE_SEC))
    target_duration = args.target_duration if args.target_duration is not None else cfg.get("target_duration")
    max_compile_clips = args.max_compile_clips if args.max_compile_clips is not None else cfg.get("max_compile_clips")
    fade_in_out = not args.no_fade_in_out and bool(cfg.get("fade_in_out", True))
    keep_audio = bool(args.keep_audio or cfg.get("keep_audio", False))
    seed = args.seed if args.seed is not None else cfg.get("seed")
    fallback_sample_long = bool(args.fallback_sample_long or cfg.get("fallback_sample_long", False))

    short_queries, comp_queries, direct_urls = build_queries_from_config(args, cfg)

    base_dir = args.clips_dir if args.clips_dir else Path(cfg.get("clips_dir") or (Path("clip_db") / project))
    short_dir, heatmap_dir, scenes_dir, curated_dir, compiled_dir = (
        base_dir / "1_raw_shorts", base_dir / "2_heatmap_moments",
        base_dir / "3_clean_scenes", base_dir / "4_curated_clips", base_dir / "5_compiled",
    )
    archive_file = base_dir / "downloaded_archive.txt"
    scened_log = base_dir / "scenedetected_files.txt"
    meta_file = base_dir / "metadata_index.json"
    quality_cache_file = base_dir / "clip_quality_cache.json"

    for d in (base_dir, short_dir, heatmap_dir, scenes_dir, curated_dir, compiled_dir):
        d.mkdir(parents=True, exist_ok=True)
    cleanup_temp_files([base_dir, short_dir, heatmap_dir, scenes_dir])
    meta_index = load_json_dict(meta_file)

    ytdlp_exe = resolve_ytdlp_executable()
    js_runtime_arg, js_runtime_desc = detect_js_runtime()

    print(f"=== SPORTS COMPILATION ENGINE | Project: {project} | Subject: {subject} ===")
    print(f"  -> Workspace: {base_dir.resolve()} | Output: {width}x{height}@{fps} ({preset_name})")

    if not (args.slice_only or args.post_only or args.compile_only):
        print(f"  -> yt-dlp: {' '.join(ytdlp_exe)} | JS runtime: {js_runtime_desc}")
        if "NONE FOUND" in js_runtime_desc:
            print("  -> [WARN] No JS runtime (deno/node/quickjs/bun) detected. Install deno: brew install deno")

        scan_dirs = [d for d in (short_dir, heatmap_dir, base_dir) if d.exists()]
        archived_ids = load_and_sync_archive(archive_file, scan_dirs)
        fetch_short_clips(short_queries, short_dir, archive_file, archived_ids, meta_file, meta_index, ytdlp_exe, js_runtime_arg, args.dl_workers, short_results, min_raw_dur, max_raw_dur, allow_vertical, max(width, height))
        fetch_heatmap_moments(comp_queries, direct_urls, short_dir, heatmap_dir, archive_file, archived_ids, meta_file, meta_index, ytdlp_exe, js_runtime_arg, args.dl_workers, comp_results, max_playlist_items, skip_edge, min_raw_dur, max_raw_dur, heatmap_threshold, max_peaks, allow_vertical, max(width, height), fallback_sample_long)

    if not (args.post_only or args.compile_only):
        slice_into_scenes(short_dir, heatmap_dir, base_dir, scenes_dir, curated_dir, scened_log, min_short_dur, max_short_dur, min_long_dur, max_clip_dur, short_ratio, args.scene_workers, skip_edge, keep_audio)

    if not args.compile_only:
        curated_records = post_process_clips(subject, scenes_dir, curated_dir, meta_file, meta_index, quality_cache_file, ytdlp_exe, js_runtime_arg, min_short_dur, max_short_dur, args.scene_workers, recheck=args.recheck)
    else:
        curated_records = load_curated_records_fast(curated_dir, quality_cache_file, min_short_dur, max_short_dur, args.scene_workers)

    if not args.no_compile:
        compile_video(
            curated_records, compiled_dir, subject, width=width, height=height, fps=fps, bitrate=bitrate,
            base_fade_dur=base_fade_dur, max_clips=max_compile_clips, target_duration=target_duration,
            pacing=pacing, short_ratio=short_ratio, min_short_dur=min_short_dur, max_short_dur=max_short_dur,
            max_clip_dur=max_clip_dur, transition_style=transition_style, explicit_transitions=explicit_transitions,
            fade_in_out=fade_in_out, keep_audio=keep_audio, seed=seed,
        )


if __name__ == "__main__":
    main()

