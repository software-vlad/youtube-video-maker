
#!/usr/bin/env python3
"""
GUITAR PLAY-ALONG ENGINE v2.3 (STRICT JSON-DRIVEN • SHEET MUSIC + TAB • HIGH-SPEED)
==================================================================================
Pure data-driven renderer: all themes, typography, tuning, amp DSP curves,
backing grooves, chords, scales, and bar-by-bar notes are defined in JSON.
Audio synthesis logic is modularly driven by the studio-grade synth.py engine.

Usage:
  python3 guitar_playalong.py song.json
  python3 guitar_playalong.py song.json --snapshot 14.5 --out preview.png
  python3 guitar_playalong.py song.json --fps 120 --res 1080p --codec auto
  python3 guitar_playalong.py song.json --fetch-fonts
  python3 guitar_playalong.py song.json --validate
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Import the modular studio-grade synthesizer engine
from synth import AudioSynthesizer

SR = 44100

RES_PRESETS: Dict[str, Tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "2160p": (3840, 2160),
}

_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "LANCZOS", 1))
_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", getattr(Image, "BILINEAR", 2))

RGB = Tuple[int, int, int]
RGBA = Tuple[int, int, int, int]

# Studio per-string palette (index 0 = Low E bottom/thickest -> 5 = High e top/thinnest)
STRING_COLORS: Tuple[RGB, ...] = (
    (152, 126, 245),  # 0: Low E (6) - Violet (Bass / Bottom)
    (236, 114, 122),  # 1: A     (5) - Coral
    (242, 156, 78),   # 2: D     (4) - Amber
    (235, 202, 74),   # 3: G     (3) - Gold
    (68, 208, 152),   # 4: B     (2) - Emerald
    (68, 194, 248),   # 5: High e(1) - Sky Cyan (Treble / Top)
)

_DEFAULT_TAB_FONT_SPEC = {
    "family": "Rubik",
    "weight": 700,
    "file": "_legible_rubik_bold.ttf",
    "url": "https://fonts.googleapis.com/css?family=Rubik:700",
}


# ==============================================================================
# 1. STRICT SCHEMA & DATA MODELS
# ==============================================================================
@dataclass(frozen=True)
class FontAssetSpec:
    family: str
    weight: int
    file: str
    url: str


@dataclass(frozen=True)
class FontConfigSpec:
    directory: str
    ui_regular: FontAssetSpec
    ui_bold: FontAssetSpec
    mono_bold: FontAssetSpec
    tab_bold: Optional[FontAssetSpec] = None


@dataclass(frozen=True)
class ThemeSpec:
    bg_top: RGB
    bg_bottom: RGB
    surface: RGB
    surface_alt: RGB
    border: RGB
    ink_primary: RGB
    ink_muted: RGB
    ink_subtle: RGB
    neck_wood: RGB
    neck_grain: RGB
    nut: RGB
    fret_wire: RGB
    inlay: RGB
    string_idle: RGB
    score_bg: RGB
    staff_line: RGB
    tab_line: RGB
    bar_line: RGB
    beat_line: RGB
    playhead: RGB
    chip_root_bg: RGB
    chip_root_ink: RGB
    chip_accent_bg: RGB
    chip_accent_ink: RGB
    chip_scale_bg: RGB
    chip_scale_ink: RGB
    pill_upcoming_bg: RGB
    pill_upcoming_ink: RGB
    pill_past_bg: RGB
    pill_past_border: RGB
    pill_past_ink: RGB
    shadow_rgba: RGBA
    fonts: FontConfigSpec


@dataclass(frozen=True)
class TimingSpec:
    bpm: float
    time_sig_num: int
    time_sig_den: int
    beats_per_bar: int
    subdivisions_per_beat: int
    count_in_beats: int
    scroll_px_per_sec: float


@dataclass(frozen=True)
class InstrumentSpec:
    open_midis: List[int]
    string_labels: List[str]
    num_frets: int


@dataclass(frozen=True)
class AmpProfileSpec:
    pre_hp_hz: float
    mid_hz: float
    mid_boost: float
    pre_lp_hz: float
    cab_hp_hz: float
    cab_res_hz: float
    cab_res_boost: float
    cab_lp_hz: float
    sat_scale: float
    asym: float
    out_gain: float
    string_bright: float


@dataclass(frozen=True)
class DrumKitSpec:
    kick_hz: Tuple[float, float]
    kick_decay: float
    kick_gain: float
    snare_hz: Tuple[float, float]
    snare_decay: float
    snare_gain: float
    rim_hz: Tuple[float, float]
    rim_decay: float
    rim_gain: float
    hat_c_hz: float
    hat_c_decay: float
    hat_c_gain: float
    hat_o_hz: float
    hat_o_decay: float
    hat_o_gain: float
    ride_hz: float
    ride_decay: float
    ride_gain: float
    crash_hz: float
    crash_decay: float
    crash_gain: float


@dataclass(frozen=True)
class DrumHitSpec:
    beat: float
    piece: str
    vel: float
    pan: float
    min_dyn: float


@dataclass(frozen=True)
class BassHitSpec:
    beat: float
    dur: float
    interval: Optional[int]
    approach_next: Optional[int]
    vel: float
    slap: bool


@dataclass(frozen=True)
class RhythmHitSpec:
    beat: float
    dur: float
    vel: float
    damp: float
    pan: float


@dataclass(frozen=True)
class GrooveSpec:
    crash_on_section_start: bool
    crash_min_dyn: float
    turnaround_snare_beats: List[Tuple[float, float, float]]
    final_hold_dur_s: float
    drums: List[DrumHitSpec]
    bass: List[BassHitSpec]
    rhythm_guitar: List[RhythmHitSpec]
    organ_pad: bool


@dataclass(frozen=True)
class BassSynthSpec:
    octave_shift: int
    bright: float
    decay: float
    gain: float


@dataclass(frozen=True)
class RhythmSynthSpec:
    gain: float
    strum_spread_s: float


@dataclass(frozen=True)
class OrganSynthSpec:
    lfo_hz: float
    gain: float
    pan: float


@dataclass(frozen=True)
class BackingSpec:
    drum_kit: DrumKitSpec
    bass_synth: BassSynthSpec
    rhythm_synth: RhythmSynthSpec
    organ_synth: OrganSynthSpec
    grooves: Dict[str, GrooveSpec]


@dataclass(frozen=True)
class MasterAudioSpec:
    reverb_taps_ms: List[Tuple[float, float]]
    reverb_mix: float
    delay_l_s: float
    delay_r_s: float
    delay_l_gain: float
    delay_r_gain: float
    count_in_click_hz: float
    count_in_gain: float


@dataclass(frozen=True)
class AudioConfigSpec:
    master: MasterAudioSpec
    amp_profiles: Dict[str, AmpProfileSpec]
    backing: BackingSpec


@dataclass(frozen=True)
class ChordVoicingSpec:
    role: str
    bass_midi: int
    voicing: List[int]


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    key_sig: int
    prefer_flats: bool
    root_pc: int
    highlight_pc: Optional[int]
    pcs: List[int]


@dataclass(frozen=True)
class NoteSpec:
    beat: float
    dur: float
    s: int
    f: int
    tech: str
    bend: float
    vib: float
    vel: float


@dataclass(frozen=True)
class BarSpec:
    chord: str
    notes: List[NoteSpec]


@dataclass(frozen=True)
class SectionSpec:
    id: int
    name: str
    subtitle: str
    tag: str
    color: RGB
    focus_frets: Optional[Tuple[int, int]]
    amp: str
    groove: str
    drive: float
    dyn: float
    scale: ScaleSpec
    tip: str
    bars: List[BarSpec]


@dataclass(frozen=True)
class SongSpec:
    title: str
    artist: str
    subtitle: str
    timing: TimingSpec
    instrument: InstrumentSpec
    theme: ThemeSpec
    audio: AudioConfigSpec
    chords: Dict[str, ChordVoicingSpec]
    sections: List[SectionSpec]
    base_dir: str


# ==============================================================================
# 2. MUSIC THEORY & STRICT JSON PARSER
# ==============================================================================
class MusicTheory:
    NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

    NOTE_TO_PC: Dict[str, int] = {
        "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
        "E": 4, "FB": 4, "E#": 5, "F": 5, "F#": 6, "GB": 6, "G": 7,
        "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11, "CB": 11,
    }

    SHARP_MAP: List[Tuple[int, str]] = [
        (0, ""), (0, "#"), (1, ""), (1, "#"), (2, ""), (3, ""),
        (3, "#"), (4, ""), (4, "#"), (5, ""), (5, "#"), (6, ""),
    ]
    FLAT_MAP: List[Tuple[int, str]] = [
        (0, ""), (1, "b"), (1, ""), (2, "b"), (2, ""), (3, ""),
        (4, "b"), (4, ""), (5, "b"), (5, ""), (6, "b"), (6, ""),
    ]

    KEY_SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6]
    KEY_FLAT_ORDER = [6, 2, 5, 1, 4, 0, 3]

    @classmethod
    def pc_name(cls, pc: int, prefer_flats: bool) -> str:
        names = cls.NOTE_NAMES_FLAT if prefer_flats else cls.NOTE_NAMES_SHARP
        return names[pc % 12]

    @classmethod
    def parse_pc(cls, val: str, path: str) -> int:
        key = val.strip().upper()
        if key not in cls.NOTE_TO_PC:
            raise ValueError(f"Invalid pitch class {val!r} at '{path}'")
        return cls.NOTE_TO_PC[key]

    @classmethod
    def parse_pitch_midi(cls, val: Union[int, str], path: str) -> int:
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        m = re.match(r"^([A-Ga-g][#b]?)(-?\d+)$", str(val).strip())
        if not m:
            raise ValueError(f"Expected note with octave like 'E2' or MIDI int at '{path}', got {val!r}")
        pc = cls.parse_pc(m.group(1), path)
        octv = int(m.group(2))
        return (octv + 1) * 12 + pc

    @staticmethod
    def midi_to_hz(midi: float) -> float:
        return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))

    @classmethod
    def key_signature_map(cls, key_sig: int) -> Dict[int, str]:
        acc: Dict[int, str] = {d: "" for d in range(7)}
        if key_sig > 0:
            for d in cls.KEY_SHARP_ORDER[:min(7, key_sig)]:
                acc[d] = "#"
        elif key_sig < 0:
            for d in cls.KEY_FLAT_ORDER[:min(7, -key_sig)]:
                acc[d] = "b"
        return acc

    @classmethod
    def written_staff_pos(cls, sounding_midi: int, prefer_flats: bool) -> Tuple[int, int, str]:
        written = sounding_midi + 12
        pc = written % 12
        octv = (written // 12) - 1
        dia_off, acc = (cls.FLAT_MAP if prefer_flats else cls.SHARP_MAP)[pc]
        dia_idx = octv * 7 + dia_off
        staff_pos = dia_idx - 30
        return staff_pos, dia_idx, acc


class StrictJson:
    @staticmethod
    def dict(obj: Any, key: str, path: str) -> Dict[str, Any]:
        if not isinstance(obj, dict) or key not in obj or not isinstance(obj[key], dict):
            raise ValueError(f"Missing required object '{path}.{key}'")
        return obj[key]

    @staticmethod
    def list(obj: Dict[str, Any], key: str, path: str) -> List[Any]:
        if key not in obj or not isinstance(obj[key], list):
            raise ValueError(f"Missing required array '{path}.{key}'")
        return obj[key]

    @staticmethod
    def str(obj: Dict[str, Any], key: str, path: str) -> str:
        if key not in obj or not isinstance(obj[key], str) or not obj[key].strip():
            raise ValueError(f"Missing required non-empty string '{path}.{key}'")
        return obj[key].strip()

    @staticmethod
    def num(obj: Dict[str, Any], key: str, path: str) -> float:
        if key not in obj or isinstance(obj[key], bool) or not isinstance(obj[key], (int, float)):
            raise ValueError(f"Missing required number '{path}.{key}'")
        return float(obj[key])

    @staticmethod
    def integer(obj: Dict[str, Any], key: str, path: str) -> int:
        if key not in obj or isinstance(obj[key], bool) or not isinstance(obj[key], int):
            raise ValueError(f"Missing required integer '{path}.{key}'")
        return int(obj[key])

    @staticmethod
    def boolean(obj: Dict[str, Any], key: str, path: str) -> bool:
        if key not in obj or not isinstance(obj[key], bool):
            raise ValueError(f"Missing required boolean '{path}.{key}'")
        return bool(obj[key])

    @staticmethod
    def hex_rgb(val: Any, path: str) -> RGB:
        if not isinstance(val, str):
            raise ValueError(f"Expected hex color '#RRGGBB' at '{path}'")
        s = val.strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"Expected 6-digit hex color at '{path}', got {val!r}")
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))

    @classmethod
    def color(cls, obj: Dict[str, Any], key: str, path: str) -> RGB:
        if key not in obj:
            raise ValueError(f"Missing required color '{path}.{key}'")
        return cls.hex_rgb(obj[key], f"{path}.{key}")


class SongSchemaParser:
    @classmethod
    def load(cls, path: str) -> SongSpec:
        abs_path = os.path.abspath(path)
        with open(abs_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict) or raw.get("schema_version") != 2:
            raise ValueError("Expected 'schema_version': 2 in JSON root object")

        meta = StrictJson.dict(raw, "meta", "root")
        timing_d = StrictJson.dict(raw, "timing", "root")
        inst_d = StrictJson.dict(raw, "instrument", "root")
        theme_d = StrictJson.dict(raw, "theme", "root")
        audio_d = StrictJson.dict(raw, "audio", "root")
        chords_d = StrictJson.dict(raw, "chords", "root")
        secs_l = StrictJson.list(raw, "sections", "root")

        ts_arr = StrictJson.list(timing_d, "time_sig", "timing")
        if len(ts_arr) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in ts_arr):
            raise ValueError("'timing.time_sig' must be [num, den]")
        timing = TimingSpec(
            bpm=StrictJson.num(timing_d, "bpm", "timing"),
            time_sig_num=ts_arr[0],
            time_sig_den=ts_arr[1],
            beats_per_bar=StrictJson.integer(timing_d, "beats_per_bar", "timing"),
            subdivisions_per_beat=StrictJson.integer(timing_d, "subdivisions_per_beat", "timing"),
            count_in_beats=StrictJson.integer(timing_d, "count_in_beats", "timing"),
            scroll_px_per_sec=StrictJson.num(timing_d, "scroll_px_per_sec", "timing"),
        )

        raw_tuning = StrictJson.list(inst_d, "tuning", "instrument")
        raw_labels = StrictJson.list(inst_d, "string_labels", "instrument")
        if len(raw_tuning) != 6 or len(raw_labels) != 6:
            raise ValueError("'instrument.tuning' and 'instrument.string_labels' must have length 6")
        num_frets = StrictJson.integer(inst_d, "num_frets", "instrument")
        if num_frets < 12:
            raise ValueError("'instrument.num_frets' must be >= 12")
        instrument = InstrumentSpec(
            open_midis=[MusicTheory.parse_pitch_midi(v, f"instrument.tuning[{i}]") for i, v in enumerate(raw_tuning)],
            string_labels=[str(v) for v in raw_labels],
            num_frets=num_frets,
        )

        theme = cls._parse_theme(theme_d)
        audio = cls._parse_audio(audio_d)

        chords: Dict[str, ChordVoicingSpec] = {}
        for cname, cobj in chords_d.items():
            if not isinstance(cobj, dict):
                raise ValueError(f"Chord '{cname}' must be an object")
            v_arr = StrictJson.list(cobj, "voicing", f"chords.{cname}")
            if len(v_arr) != 6:
                raise ValueError(f"'chords.{cname}.voicing' must have length 6")
            voicing_ints = [int(x) for x in v_arr]
            for s_idx, fv in enumerate(voicing_ints):
                if fv < -1 or fv > num_frets:
                    raise ValueError(f"Voicing fret {fv} out of range [-1, {num_frets}] at 'chords.{cname}.voicing[{s_idx}]'")
            chords[cname] = ChordVoicingSpec(
                role=StrictJson.str(cobj, "role", f"chords.{cname}"),
                bass_midi=MusicTheory.parse_pitch_midi(cobj.get("bass"), f"chords.{cname}.bass"),
                voicing=voicing_ints,
            )

        if not secs_l:
            raise ValueError("'sections' array must contain at least one section")


        sections: List[SectionSpec] = []
        for idx, sobj in enumerate(secs_l):
            sp = f"sections[{idx}]"
            sid = StrictJson.integer(sobj, "id", sp)
            amp_name = StrictJson.str(sobj, "amp", sp)
            groove_name = StrictJson.str(sobj, "groove", sp)
            ff_raw = sobj.get("focus_frets")
            focus_frets = (int(ff_raw[0]), int(ff_raw[1])) if ff_raw else None

            sc_d = StrictJson.dict(sobj, "scale", sp)
            hl_raw = sc_d.get("highlight")
            sc_notes = StrictJson.list(sc_d, "notes", f"{sp}.scale")
            scale = ScaleSpec(
                name=StrictJson.str(sc_d, "name", f"{sp}.scale"),
                key_sig=StrictJson.integer(sc_d, "key_sig", f"{sp}.scale"),
                prefer_flats=StrictJson.boolean(sc_d, "prefer_flats", f"{sp}.scale"),
                root_pc=MusicTheory.parse_pc(StrictJson.str(sc_d, "root", f"{sp}.scale"), f"{sp}.scale.root"),
                highlight_pc=MusicTheory.parse_pc(str(hl_raw), f"{sp}.scale.highlight") if hl_raw is not None else None,
                pcs=[MusicTheory.parse_pc(str(x), f"{sp}.scale.notes[{k}]") for k, x in enumerate(sc_notes)],
            )

            bars_raw = StrictJson.list(sobj, "bars", sp)
            if not bars_raw:
                raise ValueError(f"Section {sid} must contain at least one bar at '{sp}.bars'")

            bars: List[BarSpec] = []
            for bi, bobj in enumerate(bars_raw):
                bp = f"{sp}.bars[{bi}]"
                notes: List[NoteSpec] = []
                for ni, nobj in enumerate(StrictJson.list(bobj, "notes", bp)):
                    np_path = f"{bp}.notes[{ni}]"
                    s_val = StrictJson.integer(nobj, "s", np_path)
                    f_val = StrictJson.integer(nobj, "f", np_path)
                    if not (0 <= s_val < 6):
                        raise ValueError(f"String index 's'={s_val} out of range [0, 5] at '{np_path}'")
                    if not (0 <= f_val <= num_frets):
                        raise ValueError(f"Fret 'f'={f_val} out of range [0, {num_frets}] at '{np_path}'")
                    notes.append(NoteSpec(
                        beat=StrictJson.num(nobj, "b", np_path),
                        dur=max(0.05, StrictJson.num(nobj, "d", np_path)),
                        s=s_val,
                        f=f_val,
                        tech=str(nobj.get("t", "") or ""),
                        bend=float(nobj.get("bend", 0.0) or 0.0),
                        vib=float(nobj.get("vib", 0.0) or 0.0),
                        vel=float(nobj.get("v", 0.85) or 0.85),
                    ))
                chord_name = StrictJson.str(bobj, "chord", bp)
                if chord_name not in chords:
                    raise ValueError(f"Unknown chord {chord_name!r} at '{bp}.chord'")
                bars.append(BarSpec(chord=chord_name, notes=notes))

            sections.append(SectionSpec(
                id=sid,
                name=StrictJson.str(sobj, "name", sp),
                subtitle=StrictJson.str(sobj, "subtitle", sp),
                tag=StrictJson.str(sobj, "tag", sp),
                color=StrictJson.color(sobj, "color", sp),
                focus_frets=focus_frets,
                amp=amp_name,
                groove=groove_name,
                drive=StrictJson.num(sobj, "drive", sp),
                dyn=StrictJson.num(sobj, "dyn", sp),
                scale=scale,
                tip=StrictJson.str(sobj, "tip", sp),
                bars=bars,
            ))

        return SongSpec(
            title=StrictJson.str(meta, "title", "meta"),
            artist=StrictJson.str(meta, "artist", "meta"),
            subtitle=StrictJson.str(meta, "subtitle", "meta"),
            timing=timing,
            instrument=instrument,
            theme=theme,
            audio=audio,
            chords=chords,
            sections=sections,
            base_dir=os.path.dirname(abs_path),
        )

    @classmethod
    def _parse_theme(cls, td: Dict[str, Any]) -> ThemeSpec:
        sh = StrictJson.list(td, "shadow_rgba", "theme")
        fd = StrictJson.dict(td, "fonts", "theme")

        def p_font(k: str) -> FontAssetSpec:
            fo = StrictJson.dict(fd, k, f"theme.fonts.{k}")
            return FontAssetSpec(
                family=StrictJson.str(fo, "family", f"theme.fonts.{k}"),
                weight=StrictJson.integer(fo, "weight", f"theme.fonts.{k}"),
                file=StrictJson.str(fo, "file", f"theme.fonts.{k}"),
                url=StrictJson.str(fo, "url", f"theme.fonts.{k}"),
            )

        c = StrictJson.color
        return ThemeSpec(
            bg_top=c(td, "bg_top", "theme"), bg_bottom=c(td, "bg_bottom", "theme"),
            surface=c(td, "surface", "theme"), surface_alt=c(td, "surface_alt", "theme"),
            border=c(td, "border", "theme"), ink_primary=c(td, "ink_primary", "theme"),
            ink_muted=c(td, "ink_muted", "theme"), ink_subtle=c(td, "ink_subtle", "theme"),
            neck_wood=c(td, "neck_wood", "theme"), neck_grain=c(td, "neck_grain", "theme"),
            nut=c(td, "nut", "theme"), fret_wire=c(td, "fret_wire", "theme"),
            inlay=c(td, "inlay", "theme"), string_idle=c(td, "string_idle", "theme"),
            score_bg=c(td, "score_bg", "theme"), staff_line=c(td, "staff_line", "theme"),
            tab_line=c(td, "tab_line", "theme"), bar_line=c(td, "bar_line", "theme"),
            beat_line=c(td, "beat_line", "theme"), playhead=c(td, "playhead", "theme"),
            chip_root_bg=c(td, "chip_root_bg", "theme"), chip_root_ink=c(td, "chip_root_ink", "theme"),
            chip_accent_bg=c(td, "chip_accent_bg", "theme"), chip_accent_ink=c(td, "chip_accent_ink", "theme"),
            chip_scale_bg=c(td, "chip_scale_bg", "theme"), chip_scale_ink=c(td, "chip_scale_ink", "theme"),
            pill_upcoming_bg=c(td, "pill_upcoming_bg", "theme"), pill_upcoming_ink=c(td, "pill_upcoming_ink", "theme"),
            pill_past_bg=c(td, "pill_past_bg", "theme"), pill_past_border=c(td, "pill_past_border", "theme"),
            pill_past_ink=c(td, "pill_past_ink", "theme"),
            shadow_rgba=(sh[0], sh[1], sh[2], sh[3]),
            fonts=FontConfigSpec(
                directory=StrictJson.str(fd, "dir", "theme.fonts"),
                ui_regular=p_font("ui_regular"), ui_bold=p_font("ui_bold"),
                mono_bold=p_font("mono_bold"),
                tab_bold=p_font("tab_bold") if isinstance(fd.get("tab_bold"), dict) else None,
            ),
        )

    @classmethod
    def _parse_audio(cls, ad: Dict[str, Any]) -> AudioConfigSpec:
        md = StrictJson.dict(ad, "master", "audio")
        taps = [(float(x[0]), float(x[1])) for x in StrictJson.list(md, "reverb_taps_ms", "audio.master")]
        master = MasterAudioSpec(
            reverb_taps_ms=taps, reverb_mix=StrictJson.num(md, "reverb_mix", "audio.master"),
            delay_l_s=StrictJson.num(md, "delay_l_s", "audio.master"), delay_r_s=StrictJson.num(md, "delay_r_s", "audio.master"),
            delay_l_gain=StrictJson.num(md, "delay_l_gain", "audio.master"), delay_r_gain=StrictJson.num(md, "delay_r_gain", "audio.master"),
            count_in_click_hz=StrictJson.num(md, "count_in_click_hz", "audio.master"), count_in_gain=StrictJson.num(md, "count_in_gain", "audio.master"),
        )
        amps_d = StrictJson.dict(ad, "amp_profiles", "audio")
        amp_profiles = {
            k: AmpProfileSpec(
                pre_hp_hz=StrictJson.num(v, "pre_hp_hz", f"audio.amp_profiles.{k}"),
                mid_hz=StrictJson.num(v, "mid_hz", f"audio.amp_profiles.{k}"),
                mid_boost=StrictJson.num(v, "mid_boost", f"audio.amp_profiles.{k}"),
                pre_lp_hz=StrictJson.num(v, "pre_lp_hz", f"audio.amp_profiles.{k}"),
                cab_hp_hz=StrictJson.num(v, "cab_hp_hz", f"audio.amp_profiles.{k}"),
                cab_res_hz=StrictJson.num(v, "cab_res_hz", f"audio.amp_profiles.{k}"),
                cab_res_boost=StrictJson.num(v, "cab_res_boost", f"audio.amp_profiles.{k}"),
                cab_lp_hz=StrictJson.num(v, "cab_lp_hz", f"audio.amp_profiles.{k}"),
                sat_scale=StrictJson.num(v, "sat_scale", f"audio.amp_profiles.{k}"),
                asym=StrictJson.num(v, "asym", f"audio.amp_profiles.{k}"),
                out_gain=StrictJson.num(v, "out_gain", f"audio.amp_profiles.{k}"),
                string_bright=StrictJson.num(v, "string_bright", f"audio.amp_profiles.{k}"),
            )
            for k, v in amps_d.items()
        }
        bd = StrictJson.dict(ad, "backing", "audio")
        kd = StrictJson.dict(bd, "drum_kit", "audio.backing")
        kh, sh, rh = StrictJson.list(kd, "kick_hz", "audio.backing"), StrictJson.list(kd, "snare_hz", "audio.backing"), StrictJson.list(kd, "rim_hz", "audio.backing")
        drum_kit = DrumKitSpec(
            kick_hz=(float(kh[0]), float(kh[1])), kick_decay=StrictJson.num(kd, "kick_decay", "audio.backing"), kick_gain=StrictJson.num(kd, "kick_gain", "audio.backing"),
            snare_hz=(float(sh[0]), float(sh[1])), snare_decay=StrictJson.num(kd, "snare_decay", "audio.backing"), snare_gain=StrictJson.num(kd, "snare_gain", "audio.backing"),
            rim_hz=(float(rh[0]), float(rh[1])), rim_decay=StrictJson.num(kd, "rim_decay", "audio.backing"), rim_gain=StrictJson.num(kd, "rim_gain", "audio.backing"),
            hat_c_hz=StrictJson.num(kd, "hat_c_hz", "audio.backing"), hat_c_decay=StrictJson.num(kd, "hat_c_decay", "audio.backing"), hat_c_gain=StrictJson.num(kd, "hat_c_gain", "audio.backing"),
            hat_o_hz=StrictJson.num(kd, "hat_o_hz", "audio.backing"), hat_o_decay=StrictJson.num(kd, "hat_o_decay", "audio.backing"), hat_o_gain=StrictJson.num(kd, "hat_o_gain", "audio.backing"),
            ride_hz=StrictJson.num(kd, "ride_hz", "audio.backing"), ride_decay=StrictJson.num(kd, "ride_decay", "audio.backing"), ride_gain=StrictJson.num(kd, "ride_gain", "audio.backing"),
            crash_hz=StrictJson.num(kd, "crash_hz", "audio.backing"), crash_decay=StrictJson.num(kd, "crash_decay", "audio.backing"), crash_gain=StrictJson.num(kd, "crash_gain", "audio.backing"),
        )
        bsd, rsd, osd = StrictJson.dict(bd, "bass_synth", "audio.backing"), StrictJson.dict(bd, "rhythm_synth", "audio.backing"), StrictJson.dict(bd, "organ_synth", "audio.backing")
        grooves: Dict[str, GrooveSpec] = {}
        for gname, gobj in StrictJson.dict(bd, "grooves", "audio.backing").items():
            gp = f"audio.backing.grooves.{gname}"
            grooves[gname] = GrooveSpec(
                crash_on_section_start=StrictJson.boolean(gobj, "crash_on_section_start", gp),
                crash_min_dyn=StrictJson.num(gobj, "crash_min_dyn", gp),
                turnaround_snare_beats=[(float(t[0]), float(t[1]), float(t[2])) for t in StrictJson.list(gobj, "turnaround_snare_beats", gp)],
                final_hold_dur_s=StrictJson.num(gobj, "final_hold_dur_s", gp),
                drums=[DrumHitSpec(StrictJson.num(h, "beat", gp), StrictJson.str(h, "piece", gp), StrictJson.num(h, "vel", gp), StrictJson.num(h, "pan", gp), float(h.get("min_dyn", 0.0) or 0.0)) for h in StrictJson.list(gobj, "drums", gp)],
                bass=[BassHitSpec(StrictJson.num(h, "beat", gp), StrictJson.num(h, "dur", gp), int(h["interval"]) if h.get("interval") is not None else None, int(h["approach_next"]) if h.get("approach_next") is not None else None, StrictJson.num(h, "vel", gp), bool(h.get("slap", False))) for h in StrictJson.list(gobj, "bass", gp)],
                rhythm_guitar=[RhythmHitSpec(StrictJson.num(h, "beat", gp), StrictJson.num(h, "dur", gp), StrictJson.num(h, "vel", gp), StrictJson.num(h, "damp", gp), StrictJson.num(h, "pan", gp)) for h in StrictJson.list(gobj, "rhythm_guitar", gp)],
                organ_pad=StrictJson.boolean(gobj, "organ_pad", gp),
            )
        return AudioConfigSpec(
            master=master, amp_profiles=amp_profiles,
            backing=BackingSpec(
                drum_kit=drum_kit,
                bass_synth=BassSynthSpec(StrictJson.integer(bsd, "octave_shift", "backing"), StrictJson.num(bsd, "bright", "backing"), StrictJson.num(bsd, "decay", "backing"), StrictJson.num(bsd, "gain", "backing")),
                rhythm_synth=RhythmSynthSpec(StrictJson.num(rsd, "gain", "backing"), StrictJson.num(rsd, "strum_spread_s", "backing")),
                organ_synth=OrganSynthSpec(StrictJson.num(osd, "lfo_hz", "backing"), StrictJson.num(osd, "gain", "backing"), StrictJson.num(osd, "pan", "backing")),
                grooves=grooves,
            ),
        )


# ==============================================================================
# 3. COMPILED TIMELINE & FONT MANAGER
# ==============================================================================
@dataclass
class NoteEvent:
    t0: float
    dur: float
    bar_idx: int
    local_beat: float
    s: int
    f: int
    midi: int
    tech: str
    bend: float
    vib: float
    vel: float
    sec_id: int
    color: RGB
    drive: float
    amp: str
    prefer_flats: bool
    prev_same_t0: float = -1.0
    prev_same_f: int = -1
    next_same_t0: float = 1e9
    head_dx: float = 0.0


@dataclass
class ChordEvent:
    t0: float
    dur: float
    name: str
    role: str
    bass_midi: int
    voicing: List[int]
    sec_id: int
    bar_idx: int
    is_final_bar: bool


@dataclass
class SectionWindow:
    sec: SectionSpec
    t0: float
    t1: float
    bar_start: int
    bar_end: int


@dataclass
class CompiledTimeline:
    song: SongSpec
    total_dur: float
    ci_win: Tuple[float, float]
    sections: List[SectionWindow]
    notes: List[NoteEvent]
    note_t0s: List[float]
    chords: List[ChordEvent]
    bar_lines: List[Tuple[float, int, int, int, int]]
    beat_ticks: List[Tuple[float, int]]
    sub_ticks: List[float]
    px_per_sec: float


class TimelineCompiler:
    @staticmethod
    def compile(song: SongSpec, preview_sec: Optional[float] = None, scroll_px_override: Optional[float] = None) -> CompiledTimeline:
        spb = 60.0 / song.timing.bpm
        bpb = song.timing.beats_per_bar
        sub_n = max(1, song.timing.subdivisions_per_beat)

        sec_windows: List[SectionWindow] = []
        notes: List[NoteEvent] = []
        chords: List[ChordEvent] = []
        bar_lines: List[Tuple[float, int, int, int, int]] = []
        beat_ticks: List[Tuple[float, int]] = []
        sub_ticks: List[float] = []

        t = max(0, song.timing.count_in_beats) * spb
        ci_win = (0.0, t)
        global_bar = 0
        total_bars = sum(len(s.bars) for s in song.sections)

        for sec in song.sections:
            s_t0 = t
            n_bars = len(sec.bars)
            s_t1 = s_t0 + n_bars * bpb * spb
            sec_windows.append(SectionWindow(sec=sec, t0=s_t0, t1=s_t1, bar_start=global_bar + 1, bar_end=global_bar + n_bars))

            for b_local, bar in enumerate(sec.bars):
                global_bar += 1
                bt = s_t0 + b_local * bpb * spb
                bar_lines.append((bt, sec.id, b_local + 1, global_bar, sec.scale.key_sig))

                for beat in range(bpb):
                    t_beat = bt + beat * spb
                    if beat > 0:
                        beat_ticks.append((t_beat, beat + 1))
                    for sk in range(1, sub_n):
                        sub_ticks.append(t_beat + (sk / float(sub_n)) * spb)

                cv = song.chords[bar.chord]
                chords.append(ChordEvent(
                    t0=bt, dur=bpb * spb, name=bar.chord, role=cv.role, bass_midi=cv.bass_midi,
                    voicing=cv.voicing, sec_id=sec.id, bar_idx=global_bar - 1, is_final_bar=(global_bar == total_bars),
                ))

                for ns in bar.notes:
                    nt0 = bt + ns.beat * spb
                    ndur = ns.dur * spb
                    vel = max(0.20, min(1.0, ns.vel * sec.dyn))
                    midi = song.instrument.open_midis[ns.s] + ns.f
                    notes.append(NoteEvent(
                        t0=nt0, dur=ndur, bar_idx=global_bar - 1, local_beat=ns.beat, s=ns.s, f=ns.f,
                        midi=midi, tech=ns.tech, bend=ns.bend, vib=ns.vib, vel=vel, sec_id=sec.id,
                        color=sec.color, drive=sec.drive, amp=sec.amp, prefer_flats=sec.scale.prefer_flats,
                    ))
            t = s_t1

        notes.sort(key=lambda n: (n.t0, n.s))
        last_on_s: Dict[int, NoteEvent] = {}
        for ne in notes:
            if ne.s in last_on_s:
                prev = last_on_s[ne.s]
                if prev.t0 + prev.dur > ne.t0 - 0.01:
                    prev.dur = max(0.05, ne.t0 - prev.t0 - 0.01)
                prev.next_same_t0 = ne.t0
                ne.prev_same_t0 = prev.t0
                ne.prev_same_f = prev.f
            last_on_s[ne.s] = ne

        px_per_sec = float(scroll_px_override) if scroll_px_override is not None else song.timing.scroll_px_per_sec
        total_dur = t + 4.5
        if preview_sec is not None and preview_sec > 0.0:
            total_dur = min(total_dur, float(preview_sec))

        return CompiledTimeline(
            song=song, total_dur=total_dur, ci_win=ci_win, sections=sec_windows,
            notes=notes, note_t0s=[n.t0 for n in notes], chords=chords, bar_lines=bar_lines,
            beat_ticks=beat_ticks, sub_ticks=sub_ticks, px_per_sec=px_per_sec,
        )


class FontManager:
    def __init__(self, song: SongSpec) -> None:
        fc = song.theme.fonts
        self.font_dir = fc.directory if os.path.isabs(fc.directory) else os.path.normpath(os.path.join(song.base_dir, fc.directory))
        self.assets = {"ui_regular": fc.ui_regular, "ui_bold": fc.ui_bold, "mono_bold": fc.mono_bold}
        self._explicit_tab = fc.tab_bold is not None
        if fc.tab_bold:
            self.assets["tab_bold"] = fc.tab_bold
        self._paths: Dict[str, str] = {}
        self._weights: Dict[str, int] = {}
        self._fonts: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._glyph_cache: Dict[Tuple[str, str], bool] = {}

    @staticmethod
    def _find_system_font(prefer_mono: bool = False) -> Optional[str]:
        candidates = (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/System/Library/Fonts/Menlo.ttc",
                "C:/Windows/Fonts/consolab.ttf",
            ]
            if prefer_mono
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "C:/Windows/Fonts/arialbd.ttf",
            ]
        )
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def ensure_all(self) -> None:
        os.makedirs(self.font_dir, exist_ok=True)
        for role, spec in self.assets.items():
            lp = os.path.join(self.font_dir, spec.file)
            if not os.path.exists(lp) or os.path.getsize(lp) < 1024:
                try:
                    self._download_font(spec, lp)
                except Exception:
                    fallback = self._find_system_font(prefer_mono=("mono" in role or "tab" in role))
                    if fallback is None:
                        raise
                    lp = fallback
            self._paths[role] = lp
            self._weights[role] = spec.weight

        if not self._explicit_tab:
            rubik = FontAssetSpec(_DEFAULT_TAB_FONT_SPEC["family"], int(_DEFAULT_TAB_FONT_SPEC["weight"]), _DEFAULT_TAB_FONT_SPEC["file"], _DEFAULT_TAB_FONT_SPEC["url"])
            rp = os.path.join(self.font_dir, rubik.file)
            if not os.path.exists(rp) or os.path.getsize(rp) < 1024:
                try:
                    self._download_font(rubik, rp)
                except Exception:
                    pass
            if os.path.exists(rp) and os.path.getsize(rp) >= 1024:
                self._paths["tab_bold"] = rp
                self._weights["tab_bold"] = rubik.weight
            else:
                self._paths["tab_bold"] = self._paths["mono_bold"]
                self._weights["tab_bold"] = self._weights["mono_bold"]

    @staticmethod
    def _apply_var_weight(font: ImageFont.FreeTypeFont, target_weight: int) -> None:
        if not hasattr(font, "get_variation_axes") or not hasattr(font, "set_variation_by_axes"):
            return
        try:
            axes = font.get_variation_axes()
            if not axes:
                return
            vals = []
            changed = False
            for ax in axes:
                name = str(ax.get("name", b"")).lower()
                if "weight" in name or "wght" in name:
                    vals.append(max(float(ax.get("minimum", 100)), min(float(ax.get("maximum", 900)), float(target_weight))))
                    changed = True
                else:
                    vals.append(float(ax.get("default", 400)))
            if changed:
                font.set_variation_by_axes(vals)
        except Exception:
            pass

    @staticmethod
    def _download_font(spec: FontAssetSpec, dest: str) -> None:
        url = spec.url
        if "fonts.googleapis.com/css" in url:
            req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3.11"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                css = resp.read().decode("utf-8", errors="replace")
            m = re.search(r"url\((https://[^)]+\.(?:ttf|otf))\)", css)
            if not m:
                raise RuntimeError(f"Could not extract TTF URL: {url}")
            url = m.group(1)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        with open(dest, "wb") as fh:
            fh.write(data)

    def get(self, role: str, size: float) -> ImageFont.FreeTypeFont:
        if not self._paths:
            self.ensure_all()
        eff = role if role in self._paths else "ui_bold"
        sz = max(8, int(round(size)))
        k = (eff, sz)
        if k not in self._fonts:
            f = ImageFont.truetype(self._paths[eff], sz)
            self._apply_var_weight(f, self._weights.get(eff, 400))
            self._fonts[k] = f
        return self._fonts[k]

    def supports_char(self, role: str, ch: str) -> bool:
        k = (role, ch)
        if k not in self._glyph_cache:
            f = self.get(role, 24)
            try:
                m_ch, m_undef = bytes(f.getmask(ch)), bytes(f.getmask("\uffff"))
                self._glyph_cache[k] = len(m_ch) > 0 and m_ch != m_undef
            except Exception:
                self._glyph_cache[k] = True
        return self._glyph_cache[k]

    def sanitize_text(self, role: str, txt: str) -> str:
        repl = [("→", "->"), ("•", "|"), ("–", "-"), ("×", "x"), ("½", "1/2"), ("¼", "1/4"), ("↗", "/"), ("↘", "\\"), ("▲", "^"), ("▼", "v"), ("✕", "x")]
        for ch, sub in repl:
            if ch in txt and not self.supports_char(role, ch):
                txt = txt.replace(ch, sub)
        return txt


# ==============================================================================
# 4. GEOMETRY, COLOR HELPERS, PALETTES & SHEET MUSIC ENGINE
# ==============================================================================
def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(a: RGB, b: RGB, t: float) -> RGB:
    u = clamp(t)
    return (int(round(a[0] + (b[0] - a[0]) * u)), int(round(a[1] + (b[1] - a[1]) * u)), int(round(a[2] + (b[2] - a[2]) * u)))


def rgba(col: RGB, a: int) -> RGBA:
    return (col[0], col[1], col[2], max(0, min(255, int(a))))


def is_light_rgb(col: RGB) -> bool:
    return (0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2]) > 140.0


def contrast_ink(bg: RGB) -> RGB:
    lum = 0.2126 * (bg[0] / 255.0) + 0.7152 * (bg[1] / 255.0) + 0.0722 * (bg[2] / 255.0)
    return (10, 12, 16) if lum > 0.45 else (255, 255, 255)


def ease_out_back(x: float) -> float:
    x = clamp(x)
    return 1.0 + 2.70158 * ((x - 1.0) ** 3) + 1.70158 * ((x - 1.0) ** 2)


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])


@dataclass(frozen=True)
class NoteStylePalette:
    mono_ink: RGB
    pill_bg: RGB
    pill_fg: RGB
    pill_border: RGB
    badge_bg: RGB
    badge_fg: RGB
    badge_border: RGB
    orb_bg: RGB
    orb_fg: RGB
    orb_border: RGB


def get_note_palette(th: ThemeSpec) -> NoteStylePalette:
    light_score = is_light_rgb(th.score_bg)
    light_wood = is_light_rgb(th.neck_wood)
    return NoteStylePalette(
        mono_ink=(12, 14, 18) if light_score else (250, 252, 255),
        pill_bg=(12, 14, 18) if light_score else (252, 253, 255),
        pill_fg=(255, 255, 255) if light_score else (10, 12, 16),
        pill_border=(255, 255, 255) if light_score else (10, 12, 16),
        badge_bg=(255, 255, 255) if light_score else (12, 15, 22),
        badge_fg=(12, 14, 18) if light_score else (255, 255, 255),
        badge_border=(12, 14, 18) if light_score else (250, 252, 255),
        orb_bg=(12, 14, 18) if light_wood else (252, 253, 255),
        orb_fg=(255, 255, 255) if light_wood else (10, 12, 16),
        orb_border=(255, 255, 255) if light_wood else (10, 12, 16),
    )


def _catmull_rom_chain(pts: List[Tuple[float, float]], subs: int = 8) -> List[Tuple[float, float]]:
    if len(pts) < 4:
        return pts
    ext = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for k in range(subs):
            t = k / float(subs)
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(pts[-1])
    return out


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, txt: str, font: ImageFont.FreeTypeFont, fill: RGBA) -> None:
    b = draw.textbbox((0, 0), txt, font=font)
    draw.text((cx - (b[2] - b[0]) * 0.5 - b[0], cy - (b[3] - b[1]) * 0.5 - b[1]), txt, font=font, fill=fill)


def ellipsize(draw: ImageDraw.ImageDraw, txt: str, font: ImageFont.FreeTypeFont, max_w: float, ellipsis: str = "…") -> str:
    b = draw.textbbox((0, 0), txt, font=font)
    if (b[2] - b[0]) <= max_w:
        return txt
    t = txt
    while len(t) > 4:
        t = t[:-1]
        b = draw.textbbox((0, 0), t + ellipsis, font=font)
        if (b[2] - b[0]) <= max_w:
            return t + ellipsis
    return txt


def draw_triangle_marker(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, direction: str, fill: RGBA) -> None:
    pts = [(cx, cy - r), (cx - r * 0.95, cy + r * 0.75), (cx + r * 0.95, cy + r * 0.75)] if direction == "up" else [(cx, cy + r), (cx - r * 0.95, cy - r * 0.75), (cx + r * 0.95, cy - r * 0.75)]
    draw.polygon(pts, fill=fill)


def draw_arrow_head(draw: ImageDraw.ImageDraw, tip_x: float, tip_y: float, dir_x: float, dir_y: float, length: float, half_width: float, fill: RGBA, halo_fill: Optional[RGBA] = None) -> None:
    mag = math.hypot(dir_x, dir_y) + 1e-9
    ux, uy = dir_x / mag, dir_y / mag
    px, py = -uy, ux
    bx, by = tip_x - ux * length, tip_y - uy * length
    if halo_fill is not None:
        bx_h, by_h = tip_x - ux * (length + 3.0), tip_y - uy * (length + 3.0)
        draw.polygon([(tip_x + ux * 2.5, tip_y + uy * 2.5), (bx_h + px * (half_width + 2.5), by_h + py * (half_width + 2.5)), (bx_h - px * (half_width + 2.5), by_h - py * (half_width + 2.5))], fill=halo_fill)
    draw.polygon([(tip_x, tip_y), (bx + px * half_width, by + py * half_width), (bx - px * half_width, by - py * half_width)], fill=fill)


class LayoutMetrics:
    def __init__(self, w: int, h: int, num_frets: int) -> None:
        self.w, self.h, self.s, self.num_frets = w, h, w / 1920.0, num_frets
        S = self.s
        self.hud_box = (48 * S, 10 * S, 1872 * S, 102 * S)
        self.chord_box = (int(round(972 * S)), int(round(16 * S)), int(round(1344 * S)), int(round(96 * S)))
        self.fb_box = (48 * S, 110 * S, 1872 * S, 462 * S)
        self.fb_top_y, self.fret_num_y = 123.0 * S, 449.0 * S
        self.neck_x0, self.neck_x1, self.nut_open_x = 158.0 * S, 1852.0 * S, 128.0 * S
        self.neck_y0, self.neck_y1 = 136.0 * S, 436.0 * S
        self.string_ys = [411.0 * S, 361.0 * S, 311.0 * S, 261.0 * S, 211.0 * S, 161.0 * S]
        self.string_thick = [max(1.4, t * S) for t in (6.0, 5.0, 4.1, 3.2, 2.4, 1.8)]
        self.score_card = (int(round(48 * S)), int(round(470 * S)), int(round(1872 * S)), int(round(968 * S)))
        self.score_x0, self.score_y0, self.score_x1, self.score_y1 = int(round(52 * S)), int(round(472 * S)), int(round(1868 * S)), int(round(966 * S))
        self.score_h = self.score_y1 - self.score_y0
        self.header_w = int(round(136 * S))
        self.scroll_x0, self.scroll_w = self.score_x0 + self.header_w, self.score_x1 - (self.score_x0 + self.header_w)
        self.playhead_scroll_x = int(round(320 * S))
        self.playhead_screen_x = self.scroll_x0 + self.playhead_scroll_x
        self.staff_step, self.staff_e4_y = 6.2 * S, 126.0 * S
        self.ruler_y0, self.ruler_y1 = 174.0 * S, 202.0 * S
        self.tab_local_ys = [y * S for y in (464.0, 419.5, 375.0, 330.5, 286.0, 241.5)]
        self.tab_line_thick = [max(1.2, t * S) for t in (2.9, 2.5, 2.2, 1.85, 1.55, 1.35)]
        self.bot_box = (48 * S, 976 * S, 1872 * S, 1068 * S)

        geo = [0.0]
        acc = 0.0
        for f in range(1, num_frets + 1):
            acc += 2.0 ** (-f / 12.0)
            geo.append(acc)
        self.fret_wires = [
            self.neck_x0 + (0.72 * (f / float(num_frets)) + 0.28 * (geo[f] / acc)) * (self.neck_x1 - self.neck_x0)
            for f in range(num_frets + 1)
        ]

    def px(self, v: float) -> float:
        return v * self.s

    def fsz(self, v: float) -> float:
        return max(8.0, v * self.s)

    def staff_pos_to_local_y(self, staff_pos: int) -> float:
        return self.staff_e4_y - staff_pos * self.staff_step

    def fret_center_x(self, fret: float) -> float:
        if fret <= 0.0:
            return self.nut_open_x
        f_lo = int(math.floor(fret))
        frac = fret - f_lo
        if f_lo >= self.num_frets:
            return 0.5 * (self.fret_wires[self.num_frets - 1] + self.fret_wires[self.num_frets])
        c0 = 0.5 * (self.fret_wires[max(0, f_lo - 1)] + self.fret_wires[f_lo]) if f_lo >= 1 else self.nut_open_x
        c1 = 0.5 * (self.fret_wires[f_lo] + self.fret_wires[min(self.num_frets, f_lo + 1)])
        return lerp(c0, c1, frac)


class MusicNotationRenderer:
    @staticmethod
    def classify_rhythm(dur_beats: float, sub_per_beat: int) -> Tuple[str, bool, int, bool, bool]:
        if dur_beats >= 3.5:
            return ("hollow", False, 0, False, False)
        if dur_beats >= 2.75:
            return ("hollow", True, 0, True, False)
        if dur_beats >= 1.75:
            return ("hollow", True, 0, False, False)
        if dur_beats >= 1.35:
            return ("filled", True, 0, True, False)
        if dur_beats >= 0.85:
            return ("filled", True, 0, False, False)
        if dur_beats >= 0.62:
            return ("filled", True, 1, sub_per_beat != 3, False)
        if dur_beats >= 0.42:
            return ("filled", True, 1, False, False)
        if sub_per_beat == 3 and dur_beats >= 0.28:
            return ("filled", True, 1, False, True)
        return ("filled", True, 2, False, False)

    @staticmethod
    def make_treble_clef_8vb_sprite(lay: LayoutMetrics, th: ThemeSpec, fonts: FontManager) -> Image.Image:
        S = lay.s
        w, h = max(24, int(round(44 * S))), max(44, int(round(98 * S)))
        im3 = Image.new("RGBA", (w * 3, h * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        col = rgba(get_note_palette(th).mono_ink, 245)
        cx, cy_g = w * 3 * 0.52, h * 3 * 0.54
        u = S * 3 * 0.88
        spine = _catmull_rom_chain([(cx + 3 * u, cy_g - 38 * u), (cx - 3.5 * u, cy_g - 29 * u), (cx - 2 * u, cy_g - 15 * u), (cx + 2 * u, cy_g + 2 * u), (cx + 4 * u, cy_g + 26 * u), (cx - 1 * u, cy_g + 34 * u), (cx - 8 * u, cy_g + 30 * u)], subs=7)
        d3.line(spine, fill=col, width=max(2, int(round(3.1 * u))), joint="curve")
        top_loop = _catmull_rom_chain([(cx + 3 * u, cy_g - 38 * u), (cx + 9.5 * u, cy_g - 29 * u), (cx + 6.5 * u, cy_g - 18 * u), (cx - 7.5 * u, cy_g - 4 * u), (cx - 11.5 * u, cy_g + 9.5 * u), (cx - 3 * u, cy_g + 18.5 * u), (cx + 9.5 * u, cy_g + 13.5 * u), (cx + 11.5 * u, cy_g + 2 * u), (cx + 4 * u, cy_g - 4 * u), (cx - 3 * u, cy_g + 2 * u), (cx - 1 * u, cy_g + 8.5 * u), (cx + 5 * u, cy_g + 8 * u)], subs=7)
        d3.line(top_loop, fill=col, width=max(2, int(round(3.4 * u))), joint="curve")
        d3.ellipse([cx - 8 * u - 3.2 * u, cy_g + 30 * u - 3.2 * u, cx - 8 * u + 3.2 * u, cy_g + 30 * u + 3.2 * u], fill=col)
        draw_centered_text(d3, cx + 1 * u, cy_g + 43 * u, "8", fonts.get("tab_bold", 12 * u), rgba(th.ink_muted, 240))
        return im3.resize((w, h), _LANCZOS)

    @staticmethod
    def make_accidental_sprite(lay: LayoutMetrics, acc: str, color: RGB) -> Image.Image:
        S = lay.s
        w, h = max(12, int(round(16 * S))), max(18, int(round(26 * S)))
        u = S * 3
        im3 = Image.new("RGBA", (w * 3, h * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        cx, cy, col = w * 3 * 0.5, h * 3 * 0.5, rgba(color, 250)
        if acc == "#":
            d3.line([(cx - 2.3 * u, cy - 8.5 * u), (cx - 2.3 * u, cy + 9.5 * u)], fill=col, width=max(2, int(round(1.5 * u))))
            d3.line([(cx + 2.3 * u, cy - 9.5 * u), (cx + 2.3 * u, cy + 8.5 * u)], fill=col, width=max(2, int(round(1.5 * u))))
            d3.line([(cx - 5.2 * u, cy - 2.2 * u), (cx + 5.2 * u, cy - 4.2 * u)], fill=col, width=max(2, int(round(2.7 * u))))
            d3.line([(cx - 5.2 * u, cy + 4.2 * u), (cx + 5.2 * u, cy + 2.2 * u)], fill=col, width=max(2, int(round(2.7 * u))))
        elif acc == "b":
            d3.line([(cx - 2.6 * u, cy - 10.5 * u), (cx - 2.6 * u, cy + 6.8 * u)], fill=col, width=max(2, int(round(1.7 * u))))
            belly = _catmull_rom_chain([(cx - 2.6 * u, cy + 0.5 * u), (cx + 1.8 * u, cy - 2.6 * u), (cx + 4.4 * u, cy + 0.4 * u), (cx + 2.2 * u, cy + 4.4 * u), (cx - 2.6 * u, cy + 6.8 * u)], subs=6)
            d3.line(belly, fill=col, width=max(2, int(round(2.0 * u))), joint="curve")
        else:
            d3.line([(cx - 2.5 * u, cy - 9.5 * u), (cx - 2.5 * u, cy + 4.2 * u)], fill=col, width=max(2, int(round(1.5 * u))))
            d3.line([(cx + 2.5 * u, cy - 4.2 * u), (cx + 2.5 * u, cy + 9.5 * u)], fill=col, width=max(2, int(round(1.5 * u))))
            d3.line([(cx - 2.5 * u, cy - 2.2 * u), (cx + 2.5 * u, cy - 4.2 * u)], fill=col, width=max(2, int(round(2.5 * u))))
            d3.line([(cx - 2.5 * u, cy + 4.2 * u), (cx + 2.5 * u, cy + 2.2 * u)], fill=col, width=max(2, int(round(2.5 * u))))
        return im3.resize((w, h), _LANCZOS)

    @classmethod
    def render_notehead_sprite(cls, lay: LayoutMetrics, th: ThemeSpec, kind: str, color: RGB) -> Image.Image:
        S = lay.s
        w, h = max(14, int(round(22 * S))), max(12, int(round(16 * S)))
        im3 = Image.new("RGBA", (w * 3, h * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        cx, cy = w * 3 * 0.5, h * 3 * 0.5
        rx, ry = 5.8 * S * 3, 4.1 * S * 3
        if kind == "x":
            xw, yh, sw = 5.0 * S * 3, 4.6 * S * 3, max(2, int(round(2.6 * S * 3)))
            d3.line([(cx - xw, cy - yh), (cx + xw, cy + yh)], fill=rgba(color, 255), width=sw)
            d3.line([(cx - xw, cy + yh), (cx + xw, cy - yh)], fill=rgba(color, 255), width=sw)
            return im3.resize((w, h), _LANCZOS)

        pts, ang = [], -0.32
        ca, sa = math.cos(ang), math.sin(ang)
        for k in range(24):
            a = 2.0 * math.pi * k / 24.0
            pts.append((cx + rx * math.cos(a) * ca - ry * math.sin(a) * sa, cy + rx * math.cos(a) * sa + ry * math.sin(a) * ca))
        if kind == "filled":
            d3.polygon(pts, fill=rgba(color, 255))
        else:
            d3.polygon(pts, fill=rgba(th.score_bg, 255), outline=rgba(color, 255))
            pts_in = []
            for k in range(24):
                a = 2.0 * math.pi * k / 24.0
                pts_in.append((cx + (rx - 2.2 * S * 3) * math.cos(a) * ca - (ry - 1.9 * S * 3) * math.sin(a) * sa, cy + (rx - 2.2 * S * 3) * math.cos(a) * sa + (ry - 1.9 * S * 3) * math.sin(a) * ca))
            d3.line(pts + [pts[0]], fill=rgba(color, 255), width=max(2, int(round(2.3 * S * 3))))
            d3.polygon(pts_in, fill=rgba(th.score_bg, 255))
        return im3.resize((w, h), _LANCZOS)


# ==============================================================================
# 5. SPRITE ATLAS & PRE-BAKED ARTIFACTS
# ==============================================================================
class SpriteAtlas:
    def __init__(self, lay: LayoutMetrics, th: ThemeSpec, fonts: FontManager) -> None:
        self.lay, self.th, self.fonts = lay, th, fonts
        self.pal = get_note_palette(th)
        self._pills: OrderedDict[Tuple[int, str, bool], Image.Image] = OrderedDict()
        self._orbs: OrderedDict[Tuple[int, bool], Image.Image] = OrderedDict()
        self._noteheads: Dict[Tuple[str, RGB], Image.Image] = {}
        self._accidentals: Dict[Tuple[str, RGB], Image.Image] = {}
        self._tech_badges: OrderedDict[Tuple[str, int], Image.Image] = OrderedDict()
        self._text: OrderedDict[Tuple[str, str, int, RGBA], Image.Image] = OrderedDict()

    def paste_text(self, target: Image.Image, cx: float, cy: float, txt: str, role: str, size: float, fill: RGBA, center: bool = True) -> None:
        if not txt:
            return
        txt = self.fonts.sanitize_text(role, txt)
        sz = max(8, int(round(size)))
        k = (txt, role, sz, fill)
        im = self._text.get(k)
        if im is None:
            font = self.fonts.get(role, sz)
            b = ImageDraw.Draw(target).textbbox((0, 0), txt, font=font)
            cw, ch = max(2, (b[2] - b[0]) + 4), max(2, (b[3] - b[1]) + 4)
            im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            ImageDraw.Draw(im, "RGBA").text((2 - b[0], 2 - b[1]), txt, font=font, fill=fill)
            if len(self._text) > 1024:
                self._text.popitem(last=False)
            self._text[k] = im
        target.paste(im, (int(round(cx - im.width * 0.5)), int(round(cy - im.height * 0.5))) if center else (int(round(cx - 2)), int(round(cy - 2))), im)

    def get_notehead(self, kind: str, color: Optional[RGB] = None) -> Image.Image:
        col = self.pal.mono_ink if color is None else color
        k = (kind, col)
        if k not in self._noteheads:
            self._noteheads[k] = MusicNotationRenderer.render_notehead_sprite(self.lay, self.th, kind, col)
        return self._noteheads[k]

    def get_accidental(self, acc: str, color: Optional[RGB] = None) -> Image.Image:
        col = self.pal.mono_ink if color is None else color
        k = (acc, col)
        if k not in self._accidentals:
            self._accidentals[k] = MusicNotationRenderer.make_accidental_sprite(self.lay, acc, col)
        return self._accidentals[k]

    def get_tech_badge(self, label: str, fsz: float = 13.5) -> Image.Image:
        S = self.lay.s
        sz = max(8, int(round(fsz * S)))
        k = (label, sz)
        if k in self._tech_badges:
            return self._tech_badges[k]
        lbl_clean = self.fonts.sanitize_text("ui_bold", label)
        f3 = self.fonts.get("ui_bold", sz * 3)
        bb = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0))).textbbox((0, 0), lbl_clean, font=f3)
        cw = max(12, int(math.ceil((bb[2] - bb[0] + (14.0 + 6.0) * S * 3) / 3.0)))
        ch = max(10, int(math.ceil((bb[3] - bb[1] + (6.4 + 6.0) * S * 3) / 3.0)))
        im3 = Image.new("RGBA", (cw * 3, ch * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        x0, y0, x1, y1 = 3.0 * S * 3, 3.0 * S * 3, cw * 3 - 3.0 * S * 3, ch * 3 - 3.0 * S * 3
        rad = 5.5 * S * 3
        d3.rounded_rectangle([x0 - 2.0 * S * 3, y0 - 2.0 * S * 3, x1 + 2.0 * S * 3, y1 + 2.0 * S * 3], radius=rad + 2.0 * S * 3, fill=rgba(self.th.score_bg, 242))
        d3.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=rgba(self.pal.badge_bg, 255), outline=rgba(self.pal.badge_border, 255), width=max(2, int(round(2.1 * S * 3))))
        draw_centered_text(d3, cw * 3 * 0.5, ch * 3 * 0.5, lbl_clean, f3, rgba(self.pal.badge_fg, 255))
        im = im3.resize((cw, ch), _LANCZOS)
        if len(self._tech_badges) > 256:
            self._tech_badges.popitem(last=False)
        self._tech_badges[k] = im
        return im

    def get_tab_pill(self, fret: int, state: str, muted: bool = False) -> Image.Image:
        eff_state = "hit" if state == "hit" else "upcoming"
        k = (fret, eff_state, muted)
        if k in self._pills:
            return self._pills[k]
        S = self.lay.s
        pal = self.pal
        is_wide = (not muted) and fret >= 10
        w_log, h_log, rad, fsz = ((54 if is_wide else 44) * S, 33.5 * S, 9.5 * S, 24.5 * S) if eff_state == "hit" else ((48 if is_wide else 38) * S, 27.0 * S, 8.0 * S, 21.5 * S)
        pad = max(5, int(round(7 * S)))
        cw, ch = max(16, int(math.ceil(w_log)) + pad * 2), max(16, int(math.ceil(h_log)) + pad * 2)
        im3 = Image.new("RGBA", (cw * 3, ch * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        px0, py0, px1, py1 = pad * 3, pad * 3, (cw - pad) * 3, (ch - pad) * 3
        ko = int(round(2.6 * S * 3))
        d3.rounded_rectangle([px0 - ko, py0 - ko, px1 + ko, py1 + ko], radius=(rad + 2.6 * S) * 3, fill=rgba(self.th.score_bg, 238))
        if eff_state == "hit":
            ge = int(round(4.6 * S * 3))
            d3.rounded_rectangle([px0 - ge, py0 - ge, px1 + ge, py1 + ge], radius=(rad + 4.6 * S) * 3, fill=rgba(pal.mono_ink, 115))
        d3.rounded_rectangle([px0, py0 + int(round(1.9 * S * 3)), px1, py1 + int(round(1.9 * S * 3))], radius=rad * 3, fill=(0, 0, 0, 145 if eff_state == "hit" else 100))
        d3.rounded_rectangle([px0, py0, px1, py1], radius=rad * 3, fill=rgba(pal.pill_bg, 255), outline=rgba(pal.pill_border, 255), width=max(2, int(round((2.7 if eff_state == "hit" else 2.1) * S * 3))))
        if muted:
            cx, cy, xr = cw * 3 * 0.5, ch * 3 * 0.5, 7.2 * S * 3
            d3.line([(cx - xr, cy - xr), (cx + xr, cy + xr)], fill=rgba(pal.pill_fg, 255), width=max(3, int(round(3.4 * S * 3))))
            d3.line([(cx - xr, cy + xr), (cx + xr, cy - xr)], fill=rgba(pal.pill_fg, 255), width=max(3, int(round(3.4 * S * 3))))
        else:
            draw_centered_text(d3, cw * 3 * 0.5, ch * 3 * 0.5, str(fret), self.fonts.get("tab_bold", fsz * 3), rgba(pal.pill_fg, 255))
        im = im3.resize((cw, ch), _LANCZOS)
        if len(self._pills) > 512:
            self._pills.popitem(last=False)
        self._pills[k] = im
        return im

    def get_fret_orb(self, fret: int, muted: bool = False) -> Image.Image:
        k = (fret, muted)
        if k in self._orbs:
            return self._orbs[k]
        S, pal = self.lay.s, self.pal
        r, pad = 22.5 * S, 13.0 * S
        sz = max(36, int(math.ceil((r + pad) * 2)))
        im3 = Image.new("RGBA", (sz * 3, sz * 3), (0, 0, 0, 0))
        d3 = ImageDraw.Draw(im3, "RGBA")
        cx, cy, r3 = sz * 3 * 0.5, sz * 3 * 0.5, r * 3
        d3.ellipse([cx - r3 - 8.5 * S * 3, cy - r3 - 8.5 * S * 3, cx + r3 + 8.5 * S * 3, cy + r3 + 8.5 * S * 3], fill=rgba(pal.orb_bg, 90))
        d3.ellipse([cx - r3 - 3.5 * S * 3, cy - r3 - 3.5 * S * 3, cx + r3 + 3.5 * S * 3, cy + r3 + 3.5 * S * 3], fill=rgba(pal.orb_border, 220))
        d3.ellipse([cx - r3, cy - r3, cx + r3, cy + r3], fill=rgba(pal.orb_bg, 255), outline=rgba(pal.orb_border, 255), width=max(2, int(round(2.8 * S * 3))))
        if muted:
            xr = 8.0 * S * 3
            d3.line([(cx - xr, cy - xr), (cx + xr, cy + xr)], fill=rgba(pal.orb_fg, 255), width=max(3, int(round(3.6 * S * 3))))
            d3.line([(cx - xr, cy + xr), (cx + xr, cy - xr)], fill=rgba(pal.orb_fg, 255), width=max(3, int(round(3.6 * S * 3))))
        else:
            draw_centered_text(d3, cx, cy, str(fret), self.fonts.get("tab_bold", (20.5 if fret >= 10 else 23.5) * S * 3), rgba(pal.orb_fg, 255))
        im = im3.resize((sz, sz), _LANCZOS)
        if len(self._orbs) > 256:
            self._orbs.popitem(last=False)
        self._orbs[k] = im
        return im


def _make_scale_chip(lay: LayoutMetrics, th: ThemeSpec, fonts: FontManager, label: str, kind: str, acc: RGB, alpha_scale: float = 1.0) -> Image.Image:
    S = lay.s
    sz = max(24, int(math.ceil(33 * S)))
    im3 = Image.new("RGBA", (sz * 3, sz * 3), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(im3, "RGBA")
    cx, cy = sz * 3 * 0.5, sz * 3 * 0.5
    af = clamp(alpha_scale, 0.22, 1.0)
    if kind == "root":
        r3 = 13.0 * S * 3
        d3.rounded_rectangle([cx - r3, cy - r3, cx + r3, cy + r3], radius=5.5 * S * 3, fill=rgba(th.chip_root_bg, int(235 * af)), outline=rgba(acc, int(245 * af)), width=max(2, int(round(2.6 * S * 3))))
        draw_centered_text(d3, cx, cy, label, fonts.get("ui_bold", 14.0 * S * 3), rgba(th.chip_root_ink, int(250 * af)))
    elif kind == "accent":
        r3 = 13.5 * S * 3
        d3.polygon([(cx, cy - r3), (cx + r3, cy), (cx, cy + r3), (cx - r3, cy)], fill=rgba(th.chip_accent_bg, int(230 * af)), outline=rgba(acc, int(230 * af)), width=max(2, int(round(2.0 * S * 3))))
        draw_centered_text(d3, cx, cy, label, fonts.get("ui_bold", 12.2 * S * 3), rgba(th.chip_accent_ink, int(245 * af)))
    else:
        r3 = 11.8 * S * 3
        d3.ellipse([cx - r3, cy - r3, cx + r3, cy + r3], fill=rgba(th.chip_scale_bg, int(225 * af)), outline=rgba(acc, int(180 * af)), width=max(1, int(round(1.8 * S * 3))))
        draw_centered_text(d3, cx, cy, label, fonts.get("ui_bold", 12.6 * S * 3), rgba(th.chip_scale_ink, int(245 * af)))
    return im3.resize((sz, sz), _LANCZOS)


class BackgroundBuilder:
    @staticmethod
    def build_section_bgs(lay: LayoutMetrics, song: SongSpec, fonts: FontManager) -> Dict[int, Image.Image]:
        th = song.theme
        W, H, px = lay.w, lay.h, lay.px
        y_grid, _ = np.ogrid[:H, :W]
        u = np.clip(y_grid / float(H), 0.0, 1.0)
        bg = np.zeros((H, W, 3), dtype=np.uint8)
        for c in range(3):
            bg[..., c] = np.clip(th.bg_top[c] + (th.bg_bottom[c] - th.bg_top[c]) * u, 0, 255).astype(np.uint8)
        base = Image.fromarray(bg, "RGB").convert("RGBA")

        sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh_layer, "RGBA")
        for bx0, by0, bx1, by1, r in [(*lay.hud_box, 18), (*lay.fb_box, 18), (*lay.score_card, 18), (*lay.bot_box, 16)]:
            sd.rounded_rectangle([bx0, by0 + px(4), bx1, by1 + px(4)], radius=px(r), fill=th.shadow_rgba)
        base = Image.alpha_composite(base, sh_layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, px(5.0)))))
        d = ImageDraw.Draw(base, "RGBA")

        # Fretboard static box
        d.rounded_rectangle(list(lay.fb_box), radius=px(18), fill=rgba(th.surface, 255), outline=rgba(th.border, 255), width=max(1, int(round(px(2)))))
        d.rounded_rectangle([lay.neck_x0 - px(4), lay.neck_y0, lay.neck_x1 + px(12), lay.neck_y1], radius=px(10), fill=rgba(th.neck_wood, 255), outline=rgba(th.border, 200), width=1)
        for gy in range(int(lay.neck_y0 + px(8)), int(lay.neck_y1 - px(6)), max(4, int(round(px(9))))):
            d.line([(lay.neck_x0, gy), (lay.neck_x1 + px(10), gy)], fill=rgba(th.neck_grain, 185), width=max(1, int(round(px(2)))))

        # Distinct Top Treble Binding & Bottom Bass Binding
        d.line([(lay.neck_x0, lay.neck_y0 + px(2)), (lay.neck_x1 + px(10), lay.neck_y0 + px(2))], fill=rgba(blend_rgb((232, 238, 246), STRING_COLORS[5], 0.35), 235), width=max(2, int(round(px(3.6)))))
        d.line([(lay.neck_x0, lay.neck_y1 - px(2.5)), (lay.neck_x1 + px(10), lay.neck_y1 - px(2.5))], fill=rgba(blend_rgb((20, 22, 32), STRING_COLORS[0], 0.45), 245), width=max(2, int(round(px(4.5)))))

        mid_y = 0.5 * (lay.string_ys[2] + lay.string_ys[3])
        for f in [3, 5, 7, 9, 12, 15, 17, 19, 21, 24]:
            if f <= song.instrument.num_frets:
                fx = lay.fret_center_x(f)
                if f in (12, 24):
                    d.ellipse([fx - px(7), 0.5 * (lay.string_ys[1] + lay.string_ys[2]) - px(7), fx + px(7), 0.5 * (lay.string_ys[1] + lay.string_ys[2]) + px(7)], fill=rgba(th.inlay, 150))
                    d.ellipse([fx - px(7), 0.5 * (lay.string_ys[3] + lay.string_ys[4]) - px(7), fx + px(7), 0.5 * (lay.string_ys[3] + lay.string_ys[4]) + px(7)], fill=rgba(th.inlay, 150))
                else:
                    d.ellipse([fx - px(7), mid_y - px(7), fx + px(7), mid_y + px(7)], fill=rgba(th.inlay, 150))

        for f in range(1, song.instrument.num_frets + 1):
            d.line([(lay.fret_wires[f], lay.neck_y0 + px(4)), (lay.fret_wires[f], lay.neck_y1 - px(4))], fill=rgba(th.fret_wire, 220), width=max(1, int(round(px(3)))))
        d.rounded_rectangle([lay.fret_wires[0] - px(5), lay.neck_y0 + px(2), lay.fret_wires[0] + px(5), lay.neck_y1 - px(2)], radius=px(3), fill=rgba(th.nut, 255))

        # Top/Bottom orientation markers
        f_orient = fonts.get("ui_bold", lay.fsz(11.0))
        d.rounded_rectangle([px(56), px(113), px(224), px(133)], radius=px(6), fill=rgba(th.surface_alt, 255), outline=rgba(STRING_COLORS[5], 210), width=1)
        draw_triangle_marker(d, px(68), px(123), px(4.5), "up", rgba(STRING_COLORS[5], 255))
        draw_centered_text(d, px(148), px(123), f"TOP: 1 {song.instrument.string_labels[5]} (THIN)", f_orient, rgba(th.ink_primary, 250))

        d.rounded_rectangle([px(234), px(113), px(410), px(133)], radius=px(6), fill=rgba(th.surface_alt, 255), outline=rgba(STRING_COLORS[0], 210), width=1)
        draw_triangle_marker(d, px(246), px(123), px(4.5), "down", rgba(STRING_COLORS[0], 255))
        draw_centered_text(d, px(328), px(123), f"BOT: 6 {song.instrument.string_labels[0]} (THICK)", f_orient, rgba(th.ink_primary, 250))

        f_str, f_pin = fonts.get("tab_bold", lay.fsz(15.5)), fonts.get("tab_bold", lay.fsz(9.5))
        for s in range(6):
            sy, scol = lay.string_ys[s], STRING_COLORS[s]
            bx0, by0, bx1, by1 = px(54), sy - px(14), px(102), sy + px(14)
            d.rounded_rectangle([bx0, by0, bx1, by1], radius=px(6), fill=rgba(th.surface_alt, 255), outline=rgba(scol, 205), width=max(1, int(round(px(1.5)))))
            d.rounded_rectangle([bx0 + px(1.5), by0 + px(2), bx0 + px(7), by1 - px(2)], radius=px(3), fill=rgba(scol, 240))
            draw_centered_text(d, px(81), sy, f"{6 - s} {song.instrument.string_labels[s]}", f_str, rgba(th.ink_primary, 255))
            d.ellipse([lay.neck_x1 + px(12), sy - px(5), lay.neck_x1 + px(22), sy + px(5)], fill=rgba(scol, 225), outline=rgba(th.border, 220), width=1)
            draw_centered_text(d, lay.neck_x1 + px(17), sy, str(6 - s), f_pin, rgba(contrast_ink(scol), 255))

        f_num = fonts.get("tab_bold", lay.fsz(17.5))
        marked = {0, 3, 5, 7, 9, 12, 15, 17, 19, 21, 24}
        for f in range(0, song.instrument.num_frets + 1):
            draw_centered_text(d, lay.fret_center_x(f), lay.fret_num_y, str(f), f_num, rgba(th.ink_primary if f in marked else th.ink_muted, 255))

        d.rounded_rectangle(list(lay.score_card), radius=px(18), fill=rgba(th.score_bg, 255), outline=rgba(th.border, 255), width=max(1, int(round(px(2)))))
        d.rounded_rectangle(list(lay.bot_box), radius=px(16), fill=rgba(th.surface, 255), outline=rgba(th.border, 255), width=max(1, int(round(px(2)))))

        out: Dict[int, Image.Image] = {}
        f_leg, ellipsis = fonts.get("ui_bold", lay.fsz(11)), "…" if fonts.supports_char("ui_bold", "…") else "..."

        for sec in song.sections:
            im = base.copy()
            col = sec.color
            if sec.focus_frets:
                x_lo = lay.fret_wires[max(1, min(song.instrument.num_frets, sec.focus_frets[0])) - 1]
                x_hi = lay.fret_wires[max(1, min(song.instrument.num_frets, sec.focus_frets[1]))]
                ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
                od = ImageDraw.Draw(ov, "RGBA")
                od.rounded_rectangle([x_lo, lay.neck_y0 + px(4), x_hi, lay.neck_y1 - px(4)], radius=px(6), fill=rgba(col, 32), outline=rgba(col, 165), width=max(1, int(round(px(2)))))
                im = Image.alpha_composite(im, ov)

            sd_img = ImageDraw.Draw(im, "RGBA")
            sd_img.rounded_rectangle(list(lay.hud_box), radius=px(18), fill=rgba(th.surface, 255), outline=rgba(col, 220), width=max(1, int(round(px(2)))))
            sd_img.rounded_rectangle([px(60), px(18), px(154), px(94)], radius=px(12), fill=rgba(col, 255))
            draw_centered_text(sd_img, px(107), px(45), f"#{sec.id:02d}", fonts.get("tab_bold", lay.fsz(30)), rgba(contrast_ink(col), 255))
            draw_centered_text(sd_img, px(107), px(76), f"PART / {len(song.sections)}", fonts.get("ui_bold", lay.fsz(11)), rgba(contrast_ink(col), 225))

            f_title, f_sub = fonts.get("ui_bold", lay.fsz(22.5)), fonts.get("ui_regular", lay.fsz(15.0))
            sd_img.text((px(170), px(18)), ellipsize(sd_img, f"{song.artist} • {sec.name}", f_title, px(784), ellipsis), font=f_title, fill=rgba(th.ink_primary, 255))
            sd_img.text((px(170), px(46)), ellipsize(sd_img, sec.subtitle, f_sub, px(784), ellipsis), font=f_sub, fill=rgba(th.ink_muted, 255))

            f_pill = fonts.get("ui_bold", lay.fsz(12.0))
            m_txt = f"SCALE: {sec.scale.name.upper()} ({song.timing.time_sig_num}/{song.timing.time_sig_den})"
            mb = sd_img.textbbox((0, 0), m_txt, font=f_pill)
            p1_x1 = min(px(690), px(170) + (mb[2] - mb[0]) + px(22))
            sd_img.rounded_rectangle([px(170), px(70), p1_x1, px(94)], radius=px(7), fill=rgba(col, 32), outline=rgba(col, 195), width=1)
            draw_centered_text(sd_img, 0.5 * (px(170) + p1_x1), px(82), ellipsize(sd_img, m_txt, f_pill, p1_x1 - px(180), ellipsis), f_pill, rgba(col, 255))

            tb = sd_img.textbbox((0, 0), sec.tag, font=f_pill)
            p2_x0, p2_x1 = p1_x1 + px(10), min(px(956), p1_x1 + px(10) + (tb[2] - tb[0]) + px(20))
            if p2_x1 - p2_x0 > px(40):
                sd_img.rounded_rectangle([p2_x0, px(70), p2_x1, px(94)], radius=px(7), fill=rgba(th.surface_alt, 255), outline=rgba(th.border, 255), width=1)
                draw_centered_text(sd_img, 0.5 * (p2_x0 + p2_x1), px(82), ellipsize(sd_img, sec.tag, f_pill, p2_x1 - p2_x0 - px(10), ellipsis), f_pill, rgba(th.ink_primary, 240))

            sd_img.rounded_rectangle([px(1356), px(16), px(1680), px(96)], radius=px(14), fill=rgba(th.surface_alt, 255), outline=rgba(th.border, 255), width=max(1, int(round(px(2)))))
            sd_img.rounded_rectangle([px(1692), px(16), px(1858), px(96)], radius=px(12), fill=rgba(th.surface_alt, 255), outline=rgba(th.border, 255), width=1)

            for s in range(6):
                str_col = blend_rgb(th.string_idle, STRING_COLORS[s], 0.45)
                sd_img.line([(px(103), lay.string_ys[s]), (lay.neck_x1 + px(10), lay.string_ys[s])], fill=rgba(str_col, 225), width=max(1, int(round(lay.string_thick[s]))))

            sc_set = set(sec.scale.pcs)
            chips_in = {pc: _make_scale_chip(lay, th, fonts, MusicTheory.pc_name(pc, sec.scale.prefer_flats), "root" if pc == sec.scale.root_pc else ("accent" if (sec.scale.highlight_pc is not None and pc == sec.scale.highlight_pc) else "scale"), col, 0.88) for pc in sc_set}
            chips_out = {pc: _make_scale_chip(lay, th, fonts, MusicTheory.pc_name(pc, sec.scale.prefer_flats), "root" if pc == sec.scale.root_pc else ("accent" if (sec.scale.highlight_pc is not None and pc == sec.scale.highlight_pc) else "scale"), col, 0.45 if sec.focus_frets else 0.88) for pc in sc_set}

            for s in range(6):
                for f in range(0, song.instrument.num_frets + 1):
                    pc = (song.instrument.open_midis[s] + f) % 12
                    if pc in sc_set:
                        ch = chips_in[pc] if ((sec.focus_frets is None) or (sec.focus_frets[0] <= f <= sec.focus_frets[1]) or (f == 0)) else chips_out[pc]
                        im.paste(ch, (int(round(lay.fret_center_x(f) - ch.width * 0.5)), int(round(lay.string_ys[s] - ch.height * 0.5))), ch)

            lx, ly = px(1490), lay.fb_top_y
            sd_img.rounded_rectangle([lx - px(5), ly - px(5), lx + px(5), ly + px(5)], radius=px(2.5), fill=rgba(th.chip_root_bg, 255), outline=rgba(col, 255), width=1)
            sd_img.text((lx + px(9), ly - px(6.5)), "ROOT", font=f_leg, fill=rgba(th.ink_muted, 240))
            sd_img.polygon([(lx + px(62), ly - px(5.5)), (lx + px(67.5), ly), (lx + px(62), ly + px(5.5)), (lx + px(56.5), ly)], fill=rgba(th.chip_accent_bg, 255), outline=rgba(col, 240))
            sd_img.text((lx + px(71), ly - px(6.5)), "TONE", font=f_leg, fill=rgba(th.ink_muted, 240))
            sd_img.ellipse([lx + px(118) - px(5), ly - px(5), lx + px(118) + px(5), ly + px(5)], fill=rgba(th.chip_scale_bg, 255), outline=rgba(col, 200), width=1)
            sd_img.text((lx + px(127), ly - px(6.5)), "SCALE", font=f_leg, fill=rgba(th.ink_muted, 240))
            if sec.focus_frets:
                sd_img.text((lx + px(180), ly - px(6.5)), f"BOX {sec.focus_frets[0]}-{sec.focus_frets[1]}", font=f_leg, fill=rgba(col, 250))
            out[sec.id] = im.convert("RGB")
        return out


class ChordCardCache:
    def __init__(self, lay: LayoutMetrics, song: SongSpec, fonts: FontManager) -> None:
        self.cards: Dict[Tuple[int, str], Image.Image] = {}
        x0, y0, x1, y1 = lay.chord_box
        cw, ch, th, px = x1 - x0, y1 - y0, song.theme, lay.px
        ellipsis = "…" if fonts.supports_char("ui_regular", "…") else "..."

        for sec in song.sections:
            for cname in {b.chord for b in sec.bars}:
                k = (sec.id, cname)
                if k in self.cards:
                    continue
                cv = song.chords[cname]
                im = Image.new("RGB", (cw, ch), th.surface)
                d = ImageDraw.Draw(im, "RGBA")
                d.rounded_rectangle([0, 0, cw - 1, ch - 1], radius=px(14), fill=rgba(th.surface_alt, 255), outline=rgba(th.border, 255), width=max(1, int(round(px(2)))))
                draw_centered_text(d, px(120), px(13), "CHORD", fonts.get("ui_bold", lay.fsz(10.5)), rgba(th.ink_muted, 245))
                draw_centered_text(d, px(120), px(40), cname, fonts.get("ui_bold", lay.fsz(30 if len(cname) <= 5 else 24)), rgba(sec.color, 255))
                draw_centered_text(d, px(120), px(67), ellipsize(d, cv.role, fonts.get("ui_regular", lay.fsz(11.0)), px(215), ellipsis), fonts.get("ui_regular", lay.fsz(11.0)), rgba(th.ink_muted, 240))

                dx0, dy0, dx1, dy1 = px(258), px(22), px(352), px(72)
                sw = (dx1 - dx0) / 5.0
                pos_frets = [f for f in cv.voicing if f > 0]
                base_f = 1 if (not pos_frets or max(pos_frets) <= 4) else min(pos_frets)
                n_spaces = max(4, min(6, (max(pos_frets) - base_f + 1))) if pos_frets else 4
                fh = (dy1 - dy0) / float(n_spaces)
                dot_r = px(4.0 if n_spaces <= 4 else 3.4)

                for r in range(n_spaces + 1):
                    is_nut = (r == 0 and base_f == 1)
                    d.line([(dx0, dy0 + r * fh), (dx1, dy0 + r * fh)], fill=rgba(th.ink_primary if is_nut else th.ink_subtle, 220), width=max(1, int(round(px(3 if is_nut else 1)))))
                for s in range(6):
                    sx, fv = dx0 + s * sw, cv.voicing[s]
                    d.line([(sx, dy0), (sx, dy1)], fill=rgba(th.ink_subtle, 200), width=max(1, int(round(px(1.2)))))
                    if fv < 0:
                        draw_centered_text(d, sx, dy0 - px(8), "x", fonts.get("tab_bold", lay.fsz(10.5)), rgba(th.ink_muted, 235))
                    elif fv == 0:
                        d.ellipse([sx - px(3), dy0 - px(11), sx + px(3), dy0 - px(5)], outline=rgba(th.ink_primary, 240), width=1)
                    elif 1 <= (fv - base_f + 1) <= n_spaces:
                        cy_dot = dy0 + (fv - base_f + 0.5) * fh
                        d.ellipse([sx - dot_r, cy_dot - dot_r, sx + dot_r, cy_dot + dot_r], fill=rgba(sec.color, 255))
                if base_f > 1:
                    draw_centered_text(d, dx0 - px(10), dy0 + 0.5 * fh, str(base_f), fonts.get("tab_bold", lay.fsz(11.0)), rgba(th.ink_muted, 245))
                self.cards[k] = im


class ScoreHeaderCache:
    def __init__(self, lay: LayoutMetrics, song: SongSpec, fonts: FontManager) -> None:
        self.headers: Dict[int, Image.Image] = {}
        th, px, pal = song.theme, lay.px, get_note_palette(song.theme)
        hw, hh = lay.header_w, lay.score_h
        clef = MusicNotationRenderer.make_treble_clef_8vb_sprite(lay, th, fonts)

        for sec in song.sections:
            im = Image.new("RGB", (hw, hh), th.score_bg)
            d = ImageDraw.Draw(im, "RGBA")
            for sp in (0, 2, 4, 6, 8):
                d.line([(px(8), lay.staff_pos_to_local_y(sp)), (hw, lay.staff_pos_to_local_y(sp))], fill=rgba(th.staff_line, 235), width=max(1, int(round(px(1.5)))))
            im.paste(clef, (int(round(px(6))), int(round(lay.staff_pos_to_local_y(3) - clef.height * 0.52))), clef)

            ks, n_ks = sec.scale.key_sig, min(7, abs(sec.scale.key_sig))
            if n_ks > 0:
                p_list = ([8, 5, 9, 6, 3, 7, 4] if ks > 0 else [4, 7, 3, 6, 2, 5, 1])[:n_ks]
                step_k = min(5.5, 25.0 / max(1, n_ks))
                for idx_k, sp in enumerate(p_list):
                    acc_im = MusicNotationRenderer.make_accidental_sprite(lay, "#" if ks > 0 else "b", pal.mono_ink)
                    im.paste(acc_im, (int(round(px(50 + idx_k * step_k) - acc_im.width * 0.5)), int(round(lay.staff_pos_to_local_y(sp) - acc_im.height * 0.5))), acc_im)

            tx, f_ts = px(94 if n_ks == 0 else max(98, 58 + n_ks * min(5.5, 25.0 / n_ks) + 12)), fonts.get("tab_bold", lay.fsz(20.5))
            draw_centered_text(d, tx, lay.staff_pos_to_local_y(6), str(song.timing.time_sig_num), f_ts, rgba(pal.mono_ink, 250))
            draw_centered_text(d, tx, lay.staff_pos_to_local_y(2), str(song.timing.time_sig_den), f_ts, rgba(pal.mono_ink, 250))

            d.line([(0, lay.ruler_y0), (hw, lay.ruler_y0)], fill=rgba(th.border, 255), width=1)
            d.line([(0, lay.ruler_y1), (hw, lay.ruler_y1)], fill=rgba(th.border, 255), width=1)
            draw_centered_text(d, px(68), 0.5 * (lay.ruler_y0 + lay.ruler_y1), "MEASURE", fonts.get("ui_bold", lay.fsz(10.5)), rgba(th.ink_muted, 235))

            f_tb = fonts.get("ui_bold", lay.fsz(9.8))
            draw_triangle_marker(d, px(16), px(215), px(3.8), "up", rgba(STRING_COLORS[5], 250))
            draw_centered_text(d, px(34), px(215), "TOP", f_tb, rgba(STRING_COLORS[5], 250))
            for idx_ch, ch in enumerate(("T", "A", "B")):
                draw_centered_text(d, px(26), px(306 + idx_ch * 42), ch, fonts.get("ui_bold", lay.fsz(15.5)), rgba(sec.color, 240))
            draw_triangle_marker(d, px(16), px(481), px(3.8), "down", rgba(STRING_COLORS[0], 250))
            draw_centered_text(d, px(34), px(481), "BOT", f_tb, rgba(STRING_COLORS[0], 250))

            f_sl = fonts.get("tab_bold", lay.fsz(14.5))
            for s in range(6):
                sy, scol = lay.tab_local_ys[s], STRING_COLORS[s]
                d.line([(px(104), sy), (hw, sy)], fill=rgba(blend_rgb(th.tab_line, scol, 0.48), 255), width=max(1, int(round(lay.tab_line_thick[s]))))
                d.rounded_rectangle([px(54), sy - px(11.5), px(102), sy + px(11.5)], radius=px(5), fill=rgba(th.surface_alt, 255), outline=rgba(scol, 200), width=1)
                d.rounded_rectangle([px(55.5), sy - px(9.5), px(60), sy + px(9.5)], radius=px(2.5), fill=rgba(scol, 240))
                draw_centered_text(d, px(81), sy, f"{6 - s} {song.instrument.string_labels[s]}", f_sl, rgba(th.ink_primary, 250))
            d.line([(hw - 1, 0), (hw - 1, hh)], fill=rgba(th.border, 255), width=max(1, int(round(px(2)))))
            self.headers[sec.id] = im

    def __getitem__(self, sec_id: int) -> Image.Image:
        return self.headers[sec_id]


class ScoreRibbonRenderer:
    @classmethod
    def build(cls, lay: LayoutMetrics, tl: CompiledTimeline, atlas: SpriteAtlas, fonts: FontManager, memmap_path: Optional[str] = None) -> np.ndarray:
        t0 = time.time()
        pps, H = tl.px_per_sec * lay.s, lay.score_h
        W = max(lay.scroll_w + 64, int(math.ceil((tl.total_dur + 2.0) * pps)) + lay.playhead_scroll_x + 256)
        ribbon = np.lib.format.open_memmap(memmap_path, mode="w+", dtype=np.uint8, shape=(H, W, 3)) if memmap_path else np.empty((H, W, 3), dtype=np.uint8)
        notated = cls._prepare_notation(lay, tl, atlas, pps)
        sec_by_id = {w.sec.id: w.sec for w in tl.sections}
        chord_by_bar = {ce.bar_idx: ce for ce in tl.chords}

        for x0 in range(0, W, 4096):
            cw = min(4096, W - x0)
            tx0, tx1 = max(0, x0 - 480), min(W, x0 + cw + 480)
            tw = tx1 - tx0
            t_min, t_max = (tx0 - lay.playhead_scroll_x) / pps, (tx1 - lay.playhead_scroll_x) / pps
            im = Image.new("RGB", (tw, H), tl.song.theme.score_bg)
            d = ImageDraw.Draw(im, "RGBA")

            for sp in (0, 2, 4, 6, 8):
                d.line([(0, lay.staff_pos_to_local_y(sp)), (tw, lay.staff_pos_to_local_y(sp))], fill=rgba(tl.song.theme.staff_line, 235), width=max(1, int(round(lay.px(1.5)))))
            d.rectangle([0, lay.ruler_y0, tw, lay.ruler_y1], fill=rgba(tl.song.theme.surface, 255))
            d.line([(0, lay.ruler_y0), (tw, lay.ruler_y0)], fill=rgba(tl.song.theme.border, 255), width=1)
            d.line([(0, lay.ruler_y1), (tw, lay.ruler_y1)], fill=rgba(tl.song.theme.border, 255), width=1)
            for s in range(6):
                d.line([(0, lay.tab_local_ys[s]), (tw, lay.tab_local_ys[s])], fill=rgba(blend_rgb(tl.song.theme.tab_line, STRING_COLORS[s], 0.48), 255), width=max(1, int(round(lay.tab_line_thick[s]))))

            for st_t in tl.sub_ticks[bisect.bisect_left(tl.sub_ticks, t_min - 0.3):bisect.bisect_right(tl.sub_ticks, t_max + 0.3)]:
                sx = lay.playhead_scroll_x + st_t * pps - tx0
                d.line([(sx, lay.staff_pos_to_local_y(8)), (sx, lay.ruler_y0)], fill=rgba(tl.song.theme.beat_line, 70), width=1)
                d.line([(sx, lay.ruler_y1), (sx, H - lay.px(10))], fill=rgba(tl.song.theme.beat_line, 70), width=1)

            for tk_t, bnum in tl.beat_ticks:
                if t_min - 0.3 <= tk_t <= t_max + 0.3:
                    bx = lay.playhead_scroll_x + tk_t * pps - tx0
                    d.line([(bx, lay.staff_pos_to_local_y(8)), (bx, lay.ruler_y0)], fill=rgba(tl.song.theme.beat_line, 140), width=1)
                    d.line([(bx, lay.ruler_y1), (bx, H - lay.px(10))], fill=rgba(tl.song.theme.beat_line, 140), width=1)
                    draw_centered_text(d, bx + lay.px(8), 0.5 * (lay.ruler_y0 + lay.ruler_y1), str(bnum), fonts.get("tab_bold", lay.fsz(11)), rgba(tl.song.theme.ink_subtle, 220))

            for bt, sid, bar_in_s, gbar, _ in tl.bar_lines:
                if t_min - 2.0 <= bt <= t_max + 1.0:
                    sec_obj = sec_by_id[sid]
                    bx, scol, is_sec = lay.playhead_scroll_x + bt * pps - tx0, sec_obj.color, (bar_in_s == 1)
                    d.line([(bx, lay.px(30)), (bx, H - lay.px(8))], fill=rgba(scol if is_sec else tl.song.theme.bar_line, 235 if is_sec else 200), width=max(1, int(round(lay.px(3 if is_sec else 2)))))
                    d.text((bx + lay.px(7), lay.ruler_y0 + lay.px(5)), f"P{sid}•B1" if is_sec else f"B{gbar}", font=fonts.get("tab_bold", lay.fsz(13)), fill=rgba(scol if is_sec else tl.song.theme.ink_muted, 250))
                    ce = chord_by_bar.get(gbar - 1)
                    if ce:
                        f_ch = fonts.get("ui_bold", lay.fsz(18.5))
                        d.text((bx + lay.px(6), lay.px(4)), ce.name, font=f_ch, fill=rgba(tl.song.theme.ink_primary, 255))
                        if is_sec:
                            cb = d.textbbox((0, 0), ce.name, font=f_ch)
                            tag_x0 = bx + lay.px(14) + (cb[2] - cb[0])
                            sec_lbl = f"#{sid:02d} {sec_obj.tag}"
                            f_st = fonts.get("ui_bold", lay.fsz(11.0))
                            sb = d.textbbox((0, 0), sec_lbl, font=f_st)
                            tag_x1 = tag_x0 + (sb[2] - sb[0]) + lay.px(14)
                            d.rounded_rectangle([tag_x0, lay.px(5), tag_x1, lay.px(25)], radius=lay.px(5), fill=rgba(scol, 38), outline=rgba(scol, 200), width=1)
                            draw_centered_text(d, 0.5 * (tag_x0 + tag_x1), lay.px(15), sec_lbl, f_st, rgba(scol, 255))

            cls._draw_tile_notes(im, d, lay, tl, notated, atlas, fonts, t_min, t_max, tx0, pps)
            ribbon[:, x0:x0 + cw, :] = np.asarray(im, dtype=np.uint8)[:, (x0 - tx0):(x0 - tx0) + cw, :]

        if memmap_path and isinstance(ribbon, np.memmap):
            ribbon.flush()
        print(f"  [Ribbon] Built dual-score ribbon ({W}x{H}) in {time.time() - t0:.2f}s")
        return ribbon

    @staticmethod
    def _prepare_notation(lay: LayoutMetrics, tl: CompiledTimeline, atlas: SpriteAtlas, pps: float) -> List[Dict[str, Any]]:
        bpb, sub_n = tl.song.timing.beats_per_bar, tl.song.timing.subdivisions_per_beat
        key_by_sec = {w.sec.id: MusicTheory.key_signature_map(w.sec.scale.key_sig) for w in tl.sections}
        items: List[Dict[str, Any]] = []
        cur_bar, bar_state = -1, {}

        for ne in tl.notes:
            ne.head_dx = 0.0
            if ne.bar_idx != cur_bar:
                cur_bar, bar_state = ne.bar_idx, dict(key_by_sec[ne.sec_id])
            spos, dia_idx, raw_acc = MusicTheory.written_staff_pos(ne.midi, ne.prefer_flats)
            disp_acc = ""
            if raw_acc != bar_state.get(dia_idx % 7, ""):
                disp_acc, bar_state[dia_idx % 7] = raw_acc if raw_acc else "n", raw_acc
            head_kind, has_stem, flags, dotted, is_trip = MusicNotationRenderer.classify_rhythm(ne.dur * tl.song.timing.bpm / 60.0, sub_n)
            items.append({
                "ne": ne, "draw_pos": (spos - 7 if spos > 14 else spos), "is_8va": spos > 14,
                "acc": disp_acc, "head_kind": "x" if ne.tech == "x" else head_kind, "has_stem": has_stem,
                "flags": flags, "dotted": dotted, "is_trip": is_trip, "stem_up": (spos - 7 if spos > 14 else spos) < 4,
                "beam_grp": -1, "head_dx": 0.0, "beat_bucket": (ne.bar_idx, min(bpb - 1, int(math.floor(ne.local_beat + 1e-4)))),
                "badge_lbl": "", "badge_cx": 0.0, "badge_above": True,
            })

        i = 0
        while i < len(items):
            j = i + 1
            while j < len(items) and abs(items[j]["ne"].t0 - items[i]["ne"].t0) < 0.005:
                j += 1
            if j - i >= 2:
                sims = sorted(items[i:j], key=lambda it: it["draw_pos"])
                for k in range(len(sims) - 1):
                    if abs(sims[k + 1]["draw_pos"] - sims[k]["draw_pos"]) == 1:
                        sims[k + 1]["head_dx"] = lay.px(10.5)
                        sims[k + 1]["ne"].head_dx = lay.px(10.5)
            i = j

        grp_id, i = 0, 0
        while i < len(items):
            if items[i]["has_stem"] and items[i]["flags"] >= 1:
                j = i + 1
                while j < len(items) and items[j]["beat_bucket"] == items[i]["beat_bucket"] and items[j]["has_stem"] and items[j]["flags"] >= 1:
                    j += 1
                if len({round(items[k]["ne"].t0, 4) for k in range(i, j)}) >= 2:
                    all_up = sum(1 for k in range(i, j) if items[k]["draw_pos"] < 4) >= (j - i) / 2.0
                    for k in range(i, j):
                        items[k]["beam_grp"], items[k]["stem_up"] = grp_id, all_up
                    grp_id += 1
                i = j
            else:
                i += 1

        last_r_above, last_r_below = {s: -1e9 for s in range(6)}, {s: -1e9 for s in range(6)}
        for it in items:
            ne, nx_g = it["ne"], lay.playhead_scroll_x + it["ne"].t0 * pps
            pill_w = lay.px(48 if ne.f >= 10 else 38)
            tail_x1_g = lay.playhead_scroll_x + min(ne.t0 + ne.dur, ne.next_same_t0 - 0.03) * pps
            has_prev = (ne.prev_same_t0 >= 0) and ((ne.t0 - ne.prev_same_t0) <= 2.2)
            px0_g = (lay.playhead_scroll_x + ne.prev_same_t0 * pps) if has_prev else (nx_g - lay.px(46))
            cands, cx_pref = [], nx_g

            if ne.bend > 0.05:
                bx_end_g = max(nx_g + pill_w * 0.5 + lay.px(38), min(tail_x1_g, nx_g + lay.px(96)))
                cands = ["BEND+REL", "REL"] if ne.tech == "br" else [f"BEND {'FULL' if ne.bend >= 1.8 else ('1/2' if ne.bend >= 0.8 else '1/4')}", "FULL" if ne.bend >= 1.8 else ("1/2" if ne.bend >= 0.8 else "1/4")]
                cx_pref = 0.5 * (nx_g + pill_w * 0.45 + bx_end_g) if ne.tech == "br" else bx_end_g + lay.px(6)
            elif ne.tech in ("/", "\\"):
                cands, cx_pref = [f"SLIDE {ne.tech}", ne.tech], 0.5 * (((px0_g + lay.px(24 if ne.prev_same_f >= 10 else 19) + lay.px(3)) if has_prev else (nx_g - pill_w * 0.5 - lay.px(40))) + (nx_g - pill_w * 0.5 - lay.px(3)))
            elif ne.tech in ("h", "p"):
                cx_pref = 0.5 * (px0_g + nx_g) if has_prev else (nx_g - lay.px(24))
                cands = ["HAMMER (H)", "HAMMER", "H"] if (ne.tech == "h" and (nx_g - px0_g) >= lay.px(92)) else (["HAMMER", "H"] if ne.tech == "h" else (["PULL (P)", "PULL", "P"] if (nx_g - px0_g) >= lay.px(92) else ["PULL", "P"]))
            elif ne.tech == "pm":
                cands, cx_pref = ["P.M.", "PM"], nx_g
            elif ne.tech == "x":
                cands, cx_pref = ["MUTE x", "x"], nx_g
            elif ne.vib > 0.08:
                cands, cx_pref = ["VIB ~~~", "~~~"], max(nx_g + pill_w * 0.5 + lay.px(24), min(tail_x1_g - lay.px(16), nx_g + pill_w * 0.5 + lay.px(36)))

            for lbl in cands:
                bw = atlas.get_tech_badge(lbl, 13.0).width
                if cx_pref - bw * 0.5 >= last_r_above[ne.s] + lay.px(3):
                    it["badge_lbl"], it["badge_cx"], it["badge_above"] = lbl, cx_pref, True
                    last_r_above[ne.s] = cx_pref + bw * 0.5
                    break
                if ne.s == 0 and cx_pref - bw * 0.5 >= last_r_below[ne.s] + lay.px(3):
                    it["badge_lbl"], it["badge_cx"], it["badge_above"] = lbl, cx_pref, False
                    last_r_below[ne.s] = cx_pref + bw * 0.5
                    break
        return items

    @classmethod
    def _draw_tile_notes(cls, im: Image.Image, d: ImageDraw.ImageDraw, lay: LayoutMetrics, tl: CompiledTimeline, notated: List[Dict[str, Any]], atlas: SpriteAtlas, fonts: FontManager, t_min: float, t_max: float, tx0: int, pps: float) -> None:
        th, pal, px = tl.song.theme, atlas.pal, lay.px
        beam_groups: Dict[int, List[Tuple[float, float, Dict[str, Any]]]] = {}
        mono_col, halo_col = rgba(pal.mono_ink, 250), rgba(th.score_bg, 240)

        for idx_n in range(max(0, bisect.bisect_left(tl.note_t0s, t_min - 6.0) - 4), min(len(tl.notes), bisect.bisect_right(tl.note_t0s, t_max + 3.0) + 4)):
            it = notated[idx_n]
            ne, nx, sy = it["ne"], lay.playhead_scroll_x + it["ne"].t0 * pps - tx0, lay.staff_pos_to_local_y(it["draw_pos"])

            if it["draw_pos"] <= -2:
                for lp in range(-2, it["draw_pos"] - 1, -2):
                    d.line([(nx + it["head_dx"] - px(10), lay.staff_pos_to_local_y(lp)), (nx + it["head_dx"] + px(10), lay.staff_pos_to_local_y(lp))], fill=rgba(th.staff_line, 245), width=max(1, int(round(px(1.6)))))
            elif it["draw_pos"] >= 10:
                for lp in range(10, it["draw_pos"] + 1, 2):
                    d.line([(nx + it["head_dx"] - px(10), lay.staff_pos_to_local_y(lp)), (nx + it["head_dx"] + px(10), lay.staff_pos_to_local_y(lp))], fill=rgba(th.staff_line, 245), width=max(1, int(round(px(1.6)))))

            if it["acc"]:
                acc_im = atlas.get_accidental(it["acc"], pal.mono_ink)
                im.paste(acc_im, (int(round(nx + it["head_dx"] - px(14) - acc_im.width * 0.5)), int(round(sy - acc_im.height * 0.5))), acc_im)

            nh = atlas.get_notehead(it["head_kind"], pal.mono_ink)
            im.paste(nh, (int(round(nx + it["head_dx"] - nh.width * 0.5)), int(round(sy - nh.height * 0.5))), nh)
            if it["dotted"]:
                d.ellipse([nx + it["head_dx"] + px(9) - px(2.3), sy - px(1) - px(2.3), nx + it["head_dx"] + px(9) + px(2.3), sy - px(1) + px(2.3)], fill=mono_col)
            if it["is_8va"]:
                draw_centered_text(d, nx + it["head_dx"], sy - px(14), "8va", fonts.get("ui_bold", lay.fsz(10)), rgba(pal.mono_ink, 240))

            has_prev = (ne.prev_same_t0 >= 0) and ((ne.t0 - ne.prev_same_t0) <= 2.2)
            if ne.tech in ("h", "p") and has_prev:
                px0_s = lay.playhead_scroll_x + ne.prev_same_t0 * pps - tx0
                sl_y, sl_dir = (sy - px(13), -1.0) if it["draw_pos"] >= 4 else (sy + px(13), 1.0)
                d.line([(lerp(px0_s + px(4), nx + it["head_dx"] - px(4), k / 8.0), sl_y + sl_dir * px(7.5) * math.sin(math.pi * k / 8.0)) for k in range(9)], fill=rgba(pal.mono_ink, 225), width=max(1, int(round(px(1.8)))))
            elif ne.tech in ("/", "\\"):
                sx0_s = (lay.playhead_scroll_x + ne.prev_same_t0 * pps - tx0 + px(7)) if has_prev else (nx + it["head_dx"] - px(22))
                d.line([(sx0_s, sy + (px(7) if ne.tech == "/" else -px(7))), (nx + it["head_dx"] - px(8), sy - (px(7) if ne.tech == "/" else -px(7)) * 0.35)], fill=rgba(pal.mono_ink, 235), width=max(1, int(round(px(2.2)))))
            if ne.bend > 0.05:
                d.line([(nx + it["head_dx"] + px(9), sy + px(2)), (nx + it["head_dx"] + px(15), sy - px(12))], fill=mono_col, width=max(1, int(round(px(2.0)))))
                draw_arrow_head(d, nx + it["head_dx"] + px(15), sy - px(15), 0.25, -1.0, px(6), px(3.5), mono_col)

            if it["has_stem"]:
                sx, tip_y = nx + it["head_dx"] + px(5.4 if it["stem_up"] else -5.4), sy + (px(-30) if it["stem_up"] else px(30))
                if it["beam_grp"] >= 0:
                    beam_groups.setdefault(it["beam_grp"], []).append((sx, sy, it))
                else:
                    d.line([(sx, sy), (sx, tip_y)], fill=mono_col, width=max(1, int(round(px(1.8)))))
                    for fl in range(it["flags"]):
                        fy, dir_y = tip_y + (fl * px(6.5) if it["stem_up"] else -fl * px(6.5)), (1.0 if it["stem_up"] else -1.0)
                        d.line([(sx, fy), (sx + px(8), fy + dir_y * px(8)), (sx + px(5), fy + dir_y * px(14))], fill=mono_col, width=max(1, int(round(px(2.2)))), joint="curve")

            # TAB geometries
            ty, pill_w = lay.tab_local_ys[ne.s], px(48 if ne.f >= 10 else 38)
            tail_x1 = lay.playhead_scroll_x + min(ne.t0 + ne.dur, ne.next_same_t0 - 0.03) * pps - tx0
            tail_x0 = nx + pill_w * 0.5 + px(2)

            if tail_x1 > tail_x0 + px(8):
                if ne.vib > 0.08:
                    wx0 = tail_x0 if ne.bend <= 0.05 else max(tail_x0, nx + pill_w * 0.5 + px(38))
                    wx1 = min(max(tail_x1, wx0 + px(30)), lay.playhead_scroll_x + (ne.next_same_t0 - 0.02) * pps - tx0)
                    if wx1 > wx0 + px(10):
                        stps = max(6, int((wx1 - wx0) / px(5.5)))
                        wpts = [(lerp(wx0, wx1, k / float(stps)), ty + px(6.8) * math.sin(k * 1.55)) for k in range(stps + 1)]
                        d.line(wpts, fill=halo_col, width=max(3, int(round(px(7.2)))), joint="curve")
                        d.line(wpts, fill=rgba(pal.mono_ink, 235), width=max(2, int(round(px(3.6)))), joint="curve")
                elif ne.tech == "pm":
                    cx_d = tail_x0
                    while cx_d < tail_x1 - px(4):
                        d.line([(cx_d, ty), (min(tail_x1, cx_d + px(8)), ty)], fill=rgba(pal.mono_ink, 145), width=max(2, int(round(px(3.6)))))
                        cx_d += px(14)
                else:
                    d.line([(tail_x0, ty), (tail_x1, ty)], fill=halo_col, width=max(3, int(round(px(8.0)))))
                    d.line([(tail_x0, ty), (tail_x1, ty)], fill=rgba(pal.mono_ink, 115), width=max(2, int(round(px(4.8)))))

            if ne.bend > 0.05:
                bxs, bx_end = nx + pill_w * 0.42, max(nx + pill_w * 0.42 + px(38), min(tail_x1, nx + px(96)))
                if ne.tech == "br":
                    bx_mid = 0.5 * (bxs + bx_end)
                    bpts = _catmull_rom_chain([(bxs, ty - px(4)), (lerp(bxs, bx_mid, 0.55), ty - px(14)), (bx_mid, ty - px(26)), (lerp(bx_mid, bx_end, 0.45), ty - px(14)), (bx_end, ty - px(4))], subs=6)
                    d.line(bpts, fill=halo_col, width=max(4, int(round(px(7.4)))), joint="curve")
                    d.line(bpts, fill=mono_col, width=max(2, int(round(px(3.8)))), joint="curve")
                    draw_arrow_head(d, bx_mid, ty - px(29), 0.25, -1.0, px(9.5), px(5.8), mono_col, halo_col)
                    draw_arrow_head(d, bx_end, ty - px(1), 0.35, 1.0, px(9.5), px(5.8), mono_col, halo_col)
                else:
                    bpts = _catmull_rom_chain([(bxs, ty - px(4)), (lerp(bxs, bx_end, 0.45), ty - px(9)), (lerp(bxs, bx_end, 0.80), ty - px(19)), (bx_end, ty - px(26))], subs=6)
                    d.line(bpts, fill=halo_col, width=max(4, int(round(px(7.4)))), joint="curve")
                    d.line(bpts, fill=mono_col, width=max(2, int(round(px(3.8)))), joint="curve")
                    draw_arrow_head(d, bx_end, ty - px(30), 0.15, -1.0, px(11.0), px(6.8), mono_col, halo_col)

            if ne.tech in ("/", "\\"):
                sx0 = max((lay.playhead_scroll_x + ne.prev_same_t0 * pps - tx0 + px(24 if ne.prev_same_f >= 10 else 19) + px(3)) if has_prev else (nx - pill_w * 0.5 - px(38)), nx - pill_w * 0.5 - px(42))
                sx1 = nx - pill_w * 0.5 - px(3)
                y_s0, y_s1 = ty + (px(11) if ne.tech == "/" else -px(11)), ty + (-px(10) if ne.tech == "/" else px(10))
                d.line([(sx0, y_s0), (sx1, y_s1)], fill=halo_col, width=max(4, int(round(px(7.6)))))
                d.line([(sx0, y_s0), (sx1, y_s1)], fill=mono_col, width=max(2, int(round(px(3.8)))))
                draw_arrow_head(d, sx1, y_s1, sx1 - sx0, y_s1 - y_s0, px(10.0), px(6.0), mono_col, halo_col)

            if ne.tech in ("h", "p"):
                ax0 = (lay.playhead_scroll_x + ne.prev_same_t0 * pps - tx0 + px(4)) if has_prev else (nx - px(42))
                arc = [(lerp(ax0, nx - px(4), k / 12.0), (ty - px(13)) - px(13.0) * math.sin(math.pi * k / 12.0)) for k in range(13)]
                d.line(arc, fill=halo_col, width=max(4, int(round(px(7.0)))), joint="curve")
                d.line(arc, fill=mono_col, width=max(2, int(round(px(3.5)))), joint="curve")

        for _, grp in beam_groups.items():
            if len(grp) >= 2 and abs(grp[-1][0] - grp[0][0]) >= 2.0:
                stem_up = grp[0][2]["stem_up"]
                beam_y = clamp((min(g[1] for g in grp) - px(30)) if stem_up else (max(g[1] for g in grp) + px(30)), px(34), lay.ruler_y0 - px(8))
                for sx, sy, _ in grp:
                    d.line([(sx, sy), (sx, beam_y)], fill=mono_col, width=max(1, int(round(px(1.8)))))
                d.line([(grp[0][0], beam_y), (grp[-1][0], beam_y)], fill=mono_col, width=max(2, int(round(px(4.2)))))
                if any(g[2]["flags"] >= 2 for g in grp):
                    d.line([(grp[0][0], beam_y + (px(6) if stem_up else -px(6))), (grp[-1][0], beam_y + (px(6) if stem_up else -px(6)))], fill=mono_col, width=max(2, int(round(px(3.2)))))
                if len(grp) == 3 and all(g[2]["is_trip"] for g in grp):
                    trip_y = clamp(beam_y + (px(-9.5) if stem_up else px(9.5)), px(26), lay.ruler_y0 - px(5))
                    draw_centered_text(d, 0.5 * (grp[0][0] + grp[-1][0]), trip_y, "3", fonts.get("tab_bold", lay.fsz(11.0)), mono_col)

        for idx_n in range(max(0, bisect.bisect_left(tl.note_t0s, t_min - 6.0) - 4), min(len(tl.notes), bisect.bisect_right(tl.note_t0s, t_max + 3.0) + 4)):
            it = notated[idx_n]
            nx, ty = lay.playhead_scroll_x + it["ne"].t0 * pps - tx0, lay.tab_local_ys[it["ne"].s]
            pill = atlas.get_tab_pill(it["ne"].f, "upcoming", muted=(it["ne"].tech == "x"))
            im.paste(pill, (int(round(nx - pill.width * 0.5)), int(round(ty - pill.height * 0.5))), pill)
            if it["badge_lbl"]:
                bd = atlas.get_tech_badge(it["badge_lbl"], 13.0)
                im.paste(bd, (int(round(it["badge_cx"] - tx0 - bd.width * 0.5)), int(round(ty + (px(-22.2) if it["badge_above"] else px(22.2)) - bd.height * 0.5))), bd)


# ==============================================================================
# 6. FRAME COMPOSER
# ==============================================================================
class FrameComposer:
    def __init__(self, lay: LayoutMetrics, tl: CompiledTimeline, fonts: FontManager, atlas: SpriteAtlas, section_bgs: Dict[int, Image.Image], chord_cards: ChordCardCache, score_headers: ScoreHeaderCache, ribbon: np.ndarray) -> None:
        self.lay, self.tl, self.song, self.th = lay, tl, tl.song, tl.song.theme
        self.fonts, self.atlas, self.section_bgs = fonts, atlas, section_bgs
        self.chord_cards, self.score_headers, self.ribbon = chord_cards, score_headers, ribbon
        self._chords_by_sec = {s.id: [ce for ce in tl.chords if ce.sec_id == s.id] for s in tl.song.sections}

    @staticmethod
    def _bend_factor(ne: NoteEvent, dt: float) -> float:
        if ne.bend <= 1e-3:
            return 0.0
        if ne.tech == "br":
            u1, u2 = clamp((dt - 0.035) / max(0.05, min(0.24, ne.dur * 0.30))), clamp((dt - max(0.09, ne.dur * 0.55)) / 0.12)
            return clamp(u1 * u1 * (3.0 - 2.0 * u1) - u2 * u2 * (3.0 - 2.0 * u2))
        u = clamp((dt - 0.035) / max(0.05, min(0.25, ne.dur * 0.42)))
        return u * u * (3.0 - 2.0 * u)

    def _effective_fret(self, ne: NoteEvent, dt: float) -> float:
        if ne.tech not in ("/", "\\"):
            return float(ne.f)
        has_prev = (ne.prev_same_t0 >= 0) and ((ne.t0 - ne.prev_same_t0) <= 2.2)
        if has_prev and ((ne.tech == "/" and ne.prev_same_f < ne.f) or (ne.tech == "\\" and ne.prev_same_f > ne.f)):
            start_f = float(ne.prev_same_f)
        else:
            start_f = float(max(0, ne.f - 2)) if ne.tech == "/" else float(min(self.song.instrument.num_frets, ne.f + 2))
        slide_dur = max(0.035, min(0.16, ne.dur * 0.42))
        u_sl = clamp(dt / slide_dur)
        return lerp(start_f, float(ne.f), 0.5 * (1.0 - math.cos(math.pi * u_sl)))

    @staticmethod
    def _format_live_tech(ne: NoteEvent, arr_s: str, include_note: bool = True) -> Tuple[str, int]:
        nname = MusicTheory.pc_name(ne.midi % 12, ne.prefer_flats)
        if ne.bend > 0.05:
            tgt = MusicTheory.pc_name((ne.midi + int(round(ne.bend))) % 12, ne.prefer_flats)
            amt = "FULL" if ne.bend >= 1.8 else ("1/2" if ne.bend >= 0.8 else "1/4")
            kind = "BEND+REL" if ne.tech == "br" else "BEND"
            return (f"{nname}{arr_s}{tgt} • {kind} {amt}" if include_note else f"{kind} {amt} ({nname}{arr_s}{tgt})"), 100
        if ne.tech == "/":
            return (f"{nname} • SLIDE UP (/)" if include_note else f"SLIDE UP (/) • {nname}"), 85
        if ne.tech == "\\":
            return (f"{nname} • SLIDE DN (\\)" if include_note else f"SLIDE DOWN (\\) • {nname}"), 85
        if ne.tech == "h":
            return (f"{nname} • HAMMER (H)" if include_note else f"HAMMER-ON (H) • {nname}"), 75
        if ne.tech == "p":
            return (f"{nname} • PULL-OFF (P)" if include_note else f"PULL-OFF (P) • {nname}"), 75
        if ne.tech == "pm":
            return (f"{nname} • PALM MUTE" if include_note else f"PALM MUTE (P.M.) • {nname}"), 60
        if ne.tech == "x":
            return "DEAD NOTE (x)", 55
        if ne.vib > 0.08:
            return (f"{nname} • VIBRATO ~~~" if include_note else f"VIBRATO ~~~ • {nname}"), 50
        return nname, 10

    def render(self, fi: int, spectrum: np.ndarray, fps: int, spec_idx: Optional[int] = None, peak_hold: Optional[List[float]] = None) -> Image.Image:
        t, lay, th, pal, px = fi / float(fps), self.lay, self.th, self.atlas.pal, self.lay.px
        song, spb, bpb = self.song, 60.0 / self.song.timing.bpm, self.song.timing.beats_per_bar
        arr_s = "→" if self.fonts.supports_char("ui_bold", "→") else "->"

        cur_sw = next((w for w in self.tl.sections if w.t0 <= t < w.t1), self.tl.sections[0] if (self.tl.ci_win[0] <= t < self.tl.ci_win[1]) else self.tl.sections[-1])
        disp_idx = next((i for i, w in enumerate(self.tl.sections) if w.sec.id == cur_sw.sec.id), 0)
        sec, col = cur_sw.sec, cur_sw.sec.color
        frame = self.section_bgs[sec.id].copy()
        draw = ImageDraw.Draw(frame, "RGBA")

        cur_ce = next((ce for ce in self._chords_by_sec[sec.id] if ce.t0 <= t < ce.t0 + ce.dur), self._chords_by_sec[sec.id][0])
        frame.paste(self.chord_cards.cards[(sec.id, cur_ce.name)], (lay.chord_box[0], lay.chord_box[1]))

        bpos = (t - cur_sw.t0) / spb if cur_sw else 0.0
        bar_num = 0 if (self.tl.ci_win[0] <= t < self.tl.ci_win[1]) else min(len(sec.bars), int(bpos // bpb) + 1)
        beat_in_bar = int(((t - self.tl.ci_win[0]) / spb) % max(1, song.timing.count_in_beats)) + 1 if bar_num == 0 else int(bpos % bpb) + 1
        self.atlas.paste_text(frame, px(1518), px(32), f"COUNT-IN • {round(song.timing.bpm):g} BPM" if bar_num == 0 else f"BAR {bar_num:02d} / {len(sec.bars):02d} • {round(song.timing.bpm):g} BPM", "ui_bold", lay.fsz(13.0), rgba(th.ink_primary, 255))

        n_dots = max(1, min(6, song.timing.count_in_beats if bar_num == 0 else bpb))
        dot_span = px(224) if n_dots >= 4 else px(160)
        dot_step = dot_span / max(1, n_dots - 1) if n_dots > 1 else 0.0
        dot_x0 = px(1518) - 0.5 * dot_span
        for b in range(1, n_dots + 1):
            bx, is_on = dot_x0 + (b - 1) * dot_step, (b == beat_in_bar)
            fill_c = ((255, 255, 255) if b == 1 else col) if is_on else th.border
            if is_on:
                draw.ellipse([bx - px(17.7), px(68) - px(17.7), bx + px(17.7), px(68) + px(17.7)], outline=rgba(col, 135), width=max(1, int(round(px(2)))))
            draw.ellipse([bx - px(14.5 if is_on else 10.0), px(68) - px(14.5 if is_on else 10.0), bx + px(14.5 if is_on else 10.0), px(68) + px(14.5 if is_on else 10.0)], fill=rgba(fill_c, 255))
            self.atlas.paste_text(frame, bx, px(68), str(b), "tab_bold", lay.fsz(13.5), rgba(contrast_ink(fill_c) if is_on else th.ink_muted, 255))

        # 16-Band RTA Spectrum Analyzer + Peak-Hold Caps
        bins = spectrum[min(max(0, fi if spec_idx is None else spec_idx), len(spectrum) - 1)]
        cap_col = blend_rgb(col, (255, 255, 255), 0.55)
        bar_w = max(2.0, px(5.6))
        for b in range(16):
            val = float(bins[b])
            bx0 = px(1701 + b * 9.2)
            draw.rounded_rectangle([bx0, px(26), bx0 + bar_w, px(90)], radius=px(2.5), fill=rgba(th.border, 85))
            draw.rounded_rectangle([bx0, px(90) - px(6 + val * 56), bx0 + bar_w, px(90)], radius=px(2.5), fill=rgba(col, 235))
            if peak_hold is not None:
                peak_hold[b] = max(val, peak_hold[b] - 0.015 * (60.0 / max(15.0, float(fps))))
                ph_y = px(90) - px(6 + peak_hold[b] * 56) - px(3.0)
                draw.rounded_rectangle([bx0, ph_y, bx0 + bar_w, ph_y + max(1.5, px(2.4))], radius=px(1.2), fill=rgba(cap_col, 245))

        i_lo = bisect.bisect_left(self.tl.note_t0s, t - 5.2)
        i_hi = bisect.bisect_right(self.tl.note_t0s, t + 4.5)
        win_notes = self.tl.notes[i_lo:i_hi]
        active = [ne for ne in win_notes if ne.t0 <= t < min(ne.t0 + ne.dur + 0.045, ne.next_same_t0 - 0.002)]

        # Subtle 180ms upcoming target anticipation ring on fretboard
        active_sf = {(ne.s, ne.f) for ne in active}
        for ne in win_notes:
            dt_pre = ne.t0 - t
            if 0.0 < dt_pre <= 0.18 and (ne.s, ne.f) not in active_sf:
                u_pre = 1.0 - (dt_pre / 0.18)
                fx_u, sy_u = lay.fret_center_x(ne.f), lay.string_ys[ne.s]
                r_u = lerp(px(30.0), px(22.5), u_pre)
                draw.ellipse(
                    [fx_u - r_u, sy_u - r_u, fx_u + r_u, sy_u + r_u],
                    outline=rgba(STRING_COLORS[ne.s], int(lerp(45, 165, u_pre))),
                    width=max(1, int(round(px(1.8)))),
                )

        top_tech_txt = next((t_lbl for ne in active for t_lbl, prio in [self._format_live_tech(ne, arr_s, False)] if prio >= 50), "")
        if top_tech_txt:
            f_live = self.fonts.get("ui_bold", lay.fsz(12.5))
            bb_lt = draw.textbbox((0, 0), top_tech_txt, font=f_live)
            draw.rounded_rectangle([px(910) - (bb_lt[2] - bb_lt[0] + px(26)) * 0.5, px(112.5), px(910) + (bb_lt[2] - bb_lt[0] + px(26)) * 0.5, px(133.5)], radius=px(7), fill=rgba(pal.badge_bg, 255), outline=rgba(pal.badge_border, 255), width=max(1, int(round(px(1.8)))))
            self.atlas.paste_text(frame, px(910), lay.fb_top_y, top_tech_txt, "ui_bold", lay.fsz(12.5), rgba(pal.badge_fg, 255))
        else:
            self.atlas.paste_text(frame, px(910), lay.fb_top_y, f"FRETBOARD • {sec.scale.name.upper()}", "ui_bold", lay.fsz(11.0), rgba(th.ink_muted, 225))

        for s, ne in {ne.s: ne for ne in active}.items():
            dt, sy, thick = t - ne.t0, lay.string_ys[s], max(2, int(round(lay.string_thick[s])))
            eff_f = self._effective_fret(ne, dt)
            fx_str = lay.fret_center_x(eff_f)
            bend_dy = (1.0 if s >= 4 else -1.0) * self._bend_factor(ne, dt) * px(7.0 * ne.bend)
            damp_rate = 28.0 if ne.tech == "x" else 4.2
            amp = px((2.4 if ne.tech == "x" else 5.2) * math.exp(-dt * damp_rate) + (1.9 * math.sin(dt * 32.0) if ne.vib > 0.1 and dt > 0.12 else 0.0))
            pts = [(lerp(lay.nut_open_x if eff_f <= 0.05 else fx_str, lay.neck_x1 + px(10), k / 24.0), sy + bend_dy * (1.0 - k / 24.0) + amp * math.sin(math.pi * k / 24.0) * math.sin(dt * 95.0 + k * 0.5)) for k in range(25)]
            if eff_f > 0.05:
                draw.line([(lay.nut_open_x, sy), (fx_str, sy + bend_dy)], fill=rgba(blend_rgb(STRING_COLORS[s], (255, 255, 255), 0.35), 245), width=thick)
            draw.line(pts, fill=rgba(blend_rgb(STRING_COLORS[s], (255, 255, 255), 0.35), 255), width=thick + max(1, int(round(px(1.2)))))

        # Pass 1: Draw all active fret orbs and reserve their bounding boxes
        placed_boxes: List[Tuple[float, float, float, float]] = []
        drawn_orbs: List[Tuple[NoteEvent, float, float]] = []
        for ne in active:
            dt = t - ne.t0
            eff_f = self._effective_fret(ne, dt)
            bend_dy = (1.0 if ne.s >= 4 else -1.0) * self._bend_factor(ne, dt) * px(7.0 * ne.bend)
            fx, sy = lay.fret_center_x(eff_f), lay.string_ys[ne.s] + bend_dy
            orb = self.atlas.get_fret_orb(ne.f, muted=(ne.tech == "x"))
            sc = ease_out_back(clamp(dt / 0.08))
            od = orb.resize((max(8, int(round(orb.width * sc))), max(8, int(round(orb.height * sc)))), _BILINEAR) if sc < 0.99 else orb
            frame.paste(od, (int(round(fx - od.width * 0.5)), int(round(sy - od.height * 0.5))), od)
            placed_boxes.append((fx - px(24), sy - px(24), fx + px(24), sy + px(24)))
            drawn_orbs.append((ne, fx, sy))

        # Pass 2: Place fretboard note/tech badges with collision avoidance
        bh_half = px(13)
        for ne, fx, sy in drawn_orbs:
            badge, prio = self._format_live_tech(ne, arr_s, True)
            if len(active) < 3 or prio >= 50:
                fsz_val = 14.5 if prio >= 50 else 13.5
                f_bdg = self.fonts.get("ui_bold", lay.fsz(fsz_val))
                bb = draw.textbbox((0, 0), self.fonts.sanitize_text("ui_bold", badge), font=f_bdg)
                bw = (bb[2] - bb[0]) + px(20)
                pref_up = (ne.s < 4)
                cands_pos = [
                    (fx - bw * 0.5, sy - px(34) if pref_up else sy + px(34)),
                    (fx - bw * 0.5, sy + px(34) if pref_up else sy - px(34)),
                    (fx + px(28), sy),
                    (fx - px(28) - bw, sy),
                ]
                chosen_rect: Optional[Tuple[float, float, float, float]] = None
                fallback_rect: Optional[Tuple[float, float, float, float]] = None
                for cx0, cy_mid in cands_pos:
                    bx0 = clamp(cx0, lay.neck_x0 + px(4), lay.neck_x1 - bw - px(4))
                    by_c = clamp(cy_mid, lay.neck_y0 + px(6), lay.neck_y1 - px(6))
                    rect = (bx0, by_c - bh_half, bx0 + bw, by_c + bh_half)
                    if fallback_rect is None:
                        fallback_rect = rect
                    if not any(_rects_overlap(rect, pb, pad=px(3)) for pb in placed_boxes):
                        chosen_rect = rect
                        break
                rect = chosen_rect or fallback_rect
                if rect is not None:
                    placed_boxes.append(rect)
                    by_c = 0.5 * (rect[1] + rect[3])
                    draw.rounded_rectangle([rect[0], rect[1], rect[2], rect[3]], radius=px(7), fill=rgba(pal.badge_bg, 252), outline=rgba(pal.badge_border, 250), width=max(1, int(round(px(2.0)))))
                    self.atlas.paste_text(frame, 0.5 * (rect[0] + rect[2]), by_c, badge, "ui_bold", lay.fsz(fsz_val), rgba(pal.badge_fg, 255))

        # Blit Ribbon & Score Highlights
        pps = self.tl.px_per_sec * lay.s
        x_scroll_start = int(round(t * pps))
        if 0 <= x_scroll_start and x_scroll_start + lay.scroll_w <= self.ribbon.shape[1]:
            score_im = Image.fromarray(self.ribbon[:, x_scroll_start:x_scroll_start + lay.scroll_w, :], "RGB")
        else:
            score_im = Image.new("RGB", (lay.scroll_w, lay.score_h), th.score_bg)
            src_x0, src_x1 = max(0, x_scroll_start), min(self.ribbon.shape[1], x_scroll_start + lay.scroll_w)
            if src_x1 > src_x0:
                score_im.paste(Image.fromarray(self.ribbon[:, src_x0:src_x1, :], "RGB"), (src_x0 - x_scroll_start, 0))

        phx = lay.playhead_scroll_x
        if phx > 0:
            past_crop = score_im.crop((0, 0, phx, lay.score_h))
            score_im.paste(Image.alpha_composite(past_crop.convert("RGBA"), Image.new("RGBA", (phx, lay.score_h), rgba(th.score_bg, 52))).convert("RGB"), (0, 0))

        sd = ImageDraw.Draw(score_im, "RGBA")
        for ne in active:
            nx = phx + ne.t0 * pps - x_scroll_start
            if -px(30) <= nx <= lay.scroll_w + px(30):
                pill = self.atlas.get_tab_pill(ne.f, "hit", muted=(ne.tech == "x"))
                score_im.paste(pill, (int(round(nx - pill.width * 0.5)), int(round(lay.tab_local_ys[ne.s] - pill.height * 0.5))), pill)
                spos, _, _ = MusicTheory.written_staff_pos(ne.midi, ne.prefer_flats)
                draw_sp = spos - 7 if spos > 14 else spos
                staff_y = lay.staff_pos_to_local_y(draw_sp)
                staff_x = nx + ne.head_dx
                hkind, _, _, _, _ = MusicNotationRenderer.classify_rhythm(ne.dur * song.timing.bpm / 60.0, song.timing.subdivisions_per_beat)
                sd.ellipse([staff_x - px(10), staff_y - px(8), staff_x + px(10), staff_y + px(8)], fill=rgba(col, 68))
                nh = self.atlas.get_notehead("x" if ne.tech == "x" else hkind, col)
                score_im.paste(nh, (int(round(staff_x - nh.width * 0.5)), int(round(staff_y - nh.height * 0.5))), nh)

        sd.line([(phx, px(4)), (phx, lay.score_h - px(4))], fill=rgba(pal.mono_ink, 52), width=max(4, int(round(px(12)))))
        sd.line([(phx, px(4)), (phx, lay.score_h - px(4))], fill=rgba(th.playhead, 255), width=max(2, int(round(px(2.8)))))
        for sy_tab in lay.tab_local_ys:
            sd.line([(phx - px(5), sy_tab), (phx + px(5), sy_tab)], fill=rgba(pal.mono_ink, 240), width=max(1, int(round(px(2)))))
        is_beat1_pulse = (bar_num > 0) and ((bpos % bpb) < 0.16)
        chev_w, chev_h = (px(10), px(14)) if is_beat1_pulse else (px(8), px(12))
        sd.polygon([(phx - chev_w, px(2)), (phx + chev_w, px(2)), (phx, chev_h)], fill=rgba(col, 255))
        sd.polygon([(phx - chev_w, lay.score_h - px(2)), (phx + chev_w, lay.score_h - px(2)), (phx, lay.score_h - chev_h)], fill=rgba(col, 255))

        if self.tl.ci_win[0] <= t < self.tl.ci_win[1]:
            sd.rounded_rectangle([px(16), lay.ruler_y1 + px(14), phx - px(20), lay.score_h - px(18)], radius=px(16), fill=rgba(th.score_bg, 245), outline=rgba(col, 255), width=max(2, int(round(px(3)))))
            self.atlas.paste_text(score_im, 0.5 * (px(16) + phx - px(20)), lay.ruler_y1 + px(52), "COUNT-IN", "ui_bold", lay.fsz(19), rgba(th.ink_primary, 255))
            self.atlas.paste_text(score_im, 0.5 * (px(16) + phx - px(20)), lay.ruler_y1 + px(128), str(beat_in_bar), "tab_bold", lay.fsz(64), rgba(col, 255))
            self.atlas.paste_text(score_im, 0.5 * (px(16) + phx - px(20)), lay.ruler_y1 + px(202), f"GET READY {arr_s}", "ui_bold", lay.fsz(14), rgba(col, 245))

        frame.paste(self.score_headers.headers[sec.id], (lay.score_x0, lay.score_y0))
        frame.paste(score_im, (lay.scroll_x0, lay.score_y0))

        # Bottom Section Arc & Coach Tip
        seg_w = px(1776) / float(len(self.tl.sections))
        for i, sw in enumerate(self.tl.sections):
            sx0, sx1 = px(72) + i * seg_w + px(4), px(72) + (i + 1) * seg_w - px(4)
            is_cur = (cur_sw.sec.id == sw.sec.id)
            draw.rounded_rectangle([sx0, px(983), sx1, px(1018)], radius=px(9), fill=rgba(sw.sec.color, 44 if is_cur else (70 if t >= sw.t1 else 18)), outline=rgba(sw.sec.color, 245 if is_cur else 135), width=max(1, int(round(px(2.2 if is_cur else 1.2)))))
            if is_cur:
                draw.rounded_rectangle([sx0 + px(6), px(1010), lerp(sx0 + px(6), sx1 - px(6), clamp((t - sw.t0) / max(0.01, sw.t1 - sw.t0))), px(1015)], radius=px(2.5), fill=rgba(sw.sec.color, 255))
            self.atlas.paste_text(frame, 0.5 * (sx0 + sx1), px(997.5 if is_cur else 1000.5), f"#{sw.sec.id:02d} {sw.sec.tag}" if seg_w > px(160) else f"#{sw.sec.id:02d}", "ui_bold", lay.fsz(13), rgba(th.ink_primary if (is_cur or t >= sw.t1) else th.ink_muted, 255))

        next_sw = self.tl.sections[disp_idx + 1] if (disp_idx + 1) < len(self.tl.sections) else None
        tip_msg = f"NEXT {arr_s}  #{next_sw.sec.id:02d} {next_sw.sec.name} ({next_sw.sec.subtitle})" if (cur_sw and next_sw and (cur_sw.t1 - t) <= 4.0 * spb) else f"COACH TIP: {sec.tip}"
        self.atlas.paste_text(frame, lay.w * 0.5, px(1036), ellipsize(draw, tip_msg, self.fonts.get("ui_bold", lay.fsz(17.0)), px(1760)), "ui_bold", lay.fsz(17.0), rgba(next_sw.sec.color if (cur_sw and next_sw and (cur_sw.t1 - t) <= 4.0 * spb) else th.ink_primary, 245))
        self.atlas.paste_text(frame, lay.w * 0.5, px(1056.5), f"{int(t)//60:02d}:{int(t)%60:02d} / {int(self.tl.total_dur)//60:02d}:{int(self.tl.total_dur)%60:02d}  •  {song.title}  •  Tuning: {' '.join(song.instrument.string_labels)}  •  {fps} fps", "ui_regular", lay.fsz(11.5), rgba(th.ink_muted, 220))
        return frame


# ==============================================================================
# 7. MULTIPROCESS VIDEO ENCODER & CLI
# ==============================================================================
_WORKER: Dict[str, Any] = {}


def _detect_codec(requested: str) -> str:
    if requested != "auto":
        return requested
    if sys.platform == "darwin":
        try:
            if "h264_videotoolbox" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5).stdout:
                return "h264_videotoolbox"
        except OSError:
            pass
    return "libx264"


def _init_worker(song: SongSpec, tl: CompiledTimeline, spectrum: np.ndarray, ribbon_path: str, res_key: str, fps: int, codec: str, crf: int, preset: str, f_base: int) -> None:
    w, h = RES_PRESETS[res_key]
    lay = LayoutMetrics(w, h, song.instrument.num_frets)
    fonts = FontManager(song)
    fonts.ensure_all()
    atlas = SpriteAtlas(lay, song.theme, fonts)
    _WORKER["composer"] = FrameComposer(lay, tl, fonts, atlas, BackgroundBuilder.build_section_bgs(lay, song, fonts), ChordCardCache(lay, song, fonts), ScoreHeaderCache(lay, song, fonts), np.load(ribbon_path, mmap_mode="r"))
    _WORKER["spectrum"], _WORKER["lay"], _WORKER["fps"], _WORKER["codec"], _WORKER["crf"], _WORKER["preset"], _WORKER["f_base"] = spectrum, lay, fps, codec, crf, preset, f_base


def _render_chunk(task: Tuple[int, int, int, str]) -> Tuple[int, int, str]:
    c_idx, f0, f1, seg_path = task
    composer: FrameComposer = _WORKER["composer"]
    enc_args = ["-c:v", _WORKER["codec"]] + (
        ["-preset", _WORKER["preset"], "-crf", str(_WORKER["crf"]), "-pix_fmt", "yuv420p"]
        if _WORKER["codec"] == "libx264"
        else (["-b:v", "18M", "-pix_fmt", "yuv420p", "-allow_sw", "1"] if _WORKER["codec"] == "h264_videotoolbox" else ["-pix_fmt", "yuv420p", "-b:v", "16M"])
    )
    cmd = [
        "ffmpeg", "-y", "-nostats", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{_WORKER['lay'].w}x{_WORKER['lay'].h}",
        "-pix_fmt", "rgb24", "-r", str(_WORKER["fps"]),
        "-i", "-", *enc_args, seg_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    peak_hold = [0.06] * 16
    for fi in range(f0, f1):
        im = composer.render(fi, _WORKER["spectrum"], _WORKER["fps"], spec_idx=fi - _WORKER["f_base"], peak_hold=peak_hold)
        proc.stdin.write(memoryview(np.asarray(im, dtype=np.uint8)))
    proc.stdin.close()
    err_bytes = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg chunk {c_idx} failed: {err_bytes.decode('utf-8', errors='replace')}")
    return c_idx, (f1 - f0), seg_path


def render_snapshot(song_path: str, time_sec: float, res_key: str, fps: int, out_path: str) -> str:
    song = SongSchemaParser.load(song_path)
    tl = TimelineCompiler.compile(song)
    fonts = FontManager(song)
    fonts.ensure_all()
    w, h = RES_PRESETS[res_key]
    lay = LayoutMetrics(w, h, song.instrument.num_frets)
    atlas = SpriteAtlas(lay, song.theme, fonts)
    composer = FrameComposer(lay, tl, fonts, atlas, BackgroundBuilder.build_section_bgs(lay, song, fonts), ChordCardCache(lay, song, fonts), ScoreHeaderCache(lay, song, fonts), ScoreRibbonRenderer.build(lay, tl, atlas, fonts))
    im = composer.render(max(0, int(round(time_sec * fps))), np.full((max(0, int(round(time_sec * fps))) + 2, 16), 0.55, dtype=np.float32), fps, peak_hold=[0.72] * 16)
    abs_out = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    im.save(abs_out)
    print(f"[SNAPSHOT] {abs_out} ({w}x{h} @ t={time_sec:.2f}s)")
    return abs_out


def render_video(song_path: str, *, fps: int = 60, res: str = "1080p", no_lead: bool = False, no_backing: bool = False, metronome: bool = False, preview_sec: Optional[float] = None, start_sec: Optional[float] = None, end_sec: Optional[float] = None, workers: int = 4, codec: str = "auto", crf: int = 16, preset: str = "veryfast", scroll_px: Optional[float] = None, out_path: Optional[str] = None) -> str:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    song = SongSchemaParser.load(song_path)
    fonts = FontManager(song)
    fonts.ensure_all()
    eff_end = preview_sec if (preview_sec is not None and end_sec is None) else end_sec
    tl = TimelineCompiler.compile(song, preview_sec=eff_end, scroll_px_override=scroll_px)
    s_t0 = max(0.0, float(start_sec)) if start_sec is not None else 0.0
    s_t1 = min(tl.total_dur, float(eff_end)) if eff_end is not None else tl.total_dur
    f_start, f_end = int(round(s_t0 * fps)), max(int(round(s_t0 * fps)) + 1, int(round(s_t1 * fps)))
    total_frames = f_end - f_start
    eff_codec = _detect_codec(codec)
    out_path = os.path.abspath(out_path or f"{re.sub(r'[^A-Za-z0-9_]+', '_', song.title).strip('_').lower()}_{res.strip().lower()}_{fps}fps.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"=== {song.title.upper()} ({song.timing.time_sig_num}/{song.timing.time_sig_den} @ {song.timing.bpm:g} BPM) ===")
    print(f"Output: {RES_PRESETS[res][0]}x{RES_PRESETS[res][1]} @ {fps}fps | Codec: {eff_codec} | Frames: {total_frames} | Notes: {len(tl.notes)}")

    t_all = time.time()
    with tempfile.TemporaryDirectory(prefix="gp_v2_") as tmpdir:
        wav_path = os.path.join(tmpdir, "mix.wav")
        spectrum = AudioSynthesizer(tl).render(wav_path, fps, no_lead=no_lead, no_backing=no_backing, metronome=metronome, start_sec=s_t0, end_sec=s_t1)
        lay = LayoutMetrics(RES_PRESETS[res][0], RES_PRESETS[res][1], song.instrument.num_frets)
        atlas = SpriteAtlas(lay, song.theme, fonts)
        ribbon_path = os.path.join(tmpdir, "score_ribbon.npy")
        ScoreRibbonRenderer.build(lay, tl, atlas, fonts, memmap_path=ribbon_path)

        n_workers = max(1, min(workers, total_frames))
        t_v0 = time.time()
        if n_workers == 1:
            _init_worker(song, tl, spectrum, ribbon_path, res, fps, eff_codec, crf, preset, f_start)
            seg_paths = [_render_chunk((0, f_start, f_end, os.path.join(tmpdir, "seg_0000.mp4")))[2]]
        else:
            n_chunks = max(n_workers, min(48, total_frames // max(60, fps * 4) + 1))
            chunk_sz = int(math.ceil(total_frames / float(n_chunks)))
            tasks = [(idx, f_start + idx * chunk_sz, min(f_end, f_start + (idx + 1) * chunk_sz), os.path.join(tmpdir, f"seg_{idx:04d}.mp4")) for idx in range(n_chunks) if f_start + idx * chunk_sz < min(f_end, f_start + (idx + 1) * chunk_sz)]
            done, seg_paths = 0, [""] * len(tasks)
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(song, tl, spectrum, ribbon_path, res, fps, eff_codec, crf, preset, f_start)) as ex:
                for fut in as_completed([ex.submit(_render_chunk, tsk) for tsk in tasks]):
                    c_idx, nf, sp = fut.result()
                    seg_paths[c_idx] = sp
                    done += nf
                    cfps = done / max(0.01, time.time() - t_v0)
                    print(f"  Frames {done:6d}/{total_frames} ({100.0 * done / total_frames:5.1f}%) | {cfps:5.1f} fps | ETA {(total_frames - done) / max(1e-3, cfps):5.1f}s")

        cfile = os.path.join(tmpdir, "concat.txt")
        with open(cfile, "w", encoding="utf-8") as cf:
            for sp in seg_paths:
                safe_sp = sp.replace("\\", "/").replace("'", "'\\''")
                cf.write(f"file '{safe_sp}'\n")

        subprocess.run(
            ["ffmpeg", "-y", "-nostats", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", cfile, "-i", wav_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", out_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    print(f"[DONE] {out_path} ({os.path.getsize(out_path) / (1024.0 * 1024.0):.2f} MB) in {time.time() - t_all:.2f}s")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Strict JSON-Driven Guitar Play-Along Engine v2.3 (Sheet Music + TAB)")
    p.add_argument("song_json", help="Path to schema_version=2 song .json")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--res", choices=list(RES_PRESETS.keys()), default="1080p")
    p.add_argument("--no-lead", action="store_true")
    p.add_argument("--no-backing", action="store_true")
    p.add_argument("--metronome", action="store_true")
    p.add_argument("--preview", type=float, default=None)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--scroll-px", type=float, default=None)
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4))))
    p.add_argument("--codec", type=str, default="auto", help="auto, libx264, or h264_videotoolbox")
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--preset", type=str, default="veryfast")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--snapshot", type=float, default=None, help="Render single PNG frame at T seconds for UI inspection")
    p.add_argument("--fetch-fonts", action="store_true", help="Download configured fonts and exit")
    p.add_argument("--validate", action="store_true", help="Strictly validate JSON schema v2 and exit")
    args = p.parse_args()

    if args.validate:
        song = SongSchemaParser.load(args.song_json)
        tl = TimelineCompiler.compile(song)
        print(f"OK: {song.title} | {len(tl.sections)} sections | {len(tl.notes)} notes | {tl.total_dur:.1f}s")
        return
    if args.fetch_fonts:
        FontManager(SongSchemaParser.load(args.song_json)).ensure_all()
        print("Fonts ready.")
        return
    if args.snapshot is not None:
        render_snapshot(args.song_json, args.snapshot, args.res, args.fps, args.out or "snapshot.png")
        return

    render_video(args.song_json, fps=args.fps, res=args.res, no_lead=args.no_lead, no_backing=args.no_backing, metronome=args.metronome, preview_sec=args.preview, start_sec=args.start, end_sec=args.end, workers=args.workers, codec=args.codec, crf=args.crf, preset=args.preset, scroll_px=args.scroll_px, out_path=args.out)


if __name__ == "__main__":
    main()