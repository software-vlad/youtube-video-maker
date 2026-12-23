Here is the complete **`guitar_viz`** OpenCV Python component library for rendering **daylight-theme (pure white & jet-black)** guitar solos, riffs, chord diagrams, synchronized standard sheet music + 6-string TAB playthroughs, fretboard maps, and multi-panel PNG storyboards (**PNGs and storyboards only — no MP4s**).

All modules and `main.py` have been built, executed, and visually verified in the working directory, producing 8 high-DPI showcase PNGs/storyboards plus 16 sequential playthrough PNG frames inside `./example_outputs/`.

---

### Design & Visual Highlights

- **Pure Daylight Theme (No Dark Themes)**: Bright white canvas (`#FFFFFF`), subtle warm slate cards, light maple fretboard (`RGB 252, 247, 234`), and jet-black typography (`#121216`) throughout.
- **Equidistant 12-Note Color Wheel (Black Ink Safe)**: Every pitch class sits 30° apart around the wheel (`C` = Red, `C#` = Red-Orange, `D` = Orange, `D#` = Amber, `E` = Yellow, `F` = Lime, `F#` = Emerald Green, `G` = Teal, `G#` = Sky Blue, `A` = Cobalt Blue, `A#` = Violet, `B` = Magenta), calibrated so black text maintains $\ge 8.0$ WCAG contrast on every notehead, TAB pill, chord dot, and fretboard marker.
- **Color-Coded 6 Guitar Strings**: Each string (`1 e` Violet, `2 B` Mint, `3 G` Tangerine, `4 D` Sky Blue, `5 A` Gold, `6 E` Coral Red) has its own colored rail, tapered gauge thickness, and left-margin pill badge.
- **Google Fonts with Automatic Local Caching & System Fallback**: `GoogleFontManager` fetches and caches **Space Grotesk**, **Inter**, **JetBrains Mono**, and **Merriweather** (via Google Fonts CSS2 TTF endpoints) with automatic fallback to local TTFs and OpenCV vector fonts.
- **Synchronized Sheet Music + TAB + Fretboard + Vertical Playhead**:
  - Written treble clef (`8vb` guitar transposition), key signature, time signature, ledger lines, angled colored noteheads with note names, automatic rhythmic beaming (8th & 16th notes), hollow half/whole notes, and dotted rhythms.
  - Aligned 6-string TAB pills, rhythm beams below TAB, and guitar articulations (`bend_full`, `bend_half`, `slide_up`/`slide_down`, `hammer` H, `pull` P, `vibrato` `~~~`, `palm_mute` `P.M.`, `harmonic` `<12>`).
  - Unified royal-blue vertical playhead cursor slicing cleanly across the sheet staff and TAB simultaneously, synced to the live fretboard dot (with finger callout & slide/bend arrows), chord progression strip, header beat/note readout, and timeline scrubber.

---

### Package Structure

```text
guitar_viz/
  __init__.py        # Public package API
  music_theory.py    # Pitch/MIDI math, tunings, 8vb staff mapping, scales, chords, 12-note & 6-string color systems
  theme_fonts.py     # Daylight Theme palette, GoogleFontManager (Pillow/OpenCV), smooth rounded primitives
  music_symbols.py   # Pure OpenCV vector engraving (Treble clef, accidentals, noteheads, flags, slurs, bends, vibrato)
  components.py      # HeaderBanner, ColorWheelLegend, ChordDiagramCard, ChordProgressionStrip, SyncedSheetAndTabView, FretboardVisualizer, BeatTimelineScrubber
  storyboard.py      # High-DPI PNG frame, multi-panel Storyboard Grid, Chord Sheet, Scale Sheet, and sequential PNG exporter
main.py              # Demo script generating all showcase PNGs & storyboards into ./example_outputs/
```

---

### Complete Source Code

#### 1. `guitar_viz/__init__.py`

```python
"""
guitar_viz
----------
OpenCV Python component library for crisp daylight-theme guitar solos, riffs,
chord diagrams, synchronized sheet music + TAB playthroughs, fretboard maps,
and multi-panel PNG storyboards.
"""

from .music_theory import (
    CHORD_LIBRARY, ChordVoicing, ColorSwatch, GuitarNoteEvent, GuitarPhrase, NOTE_COLOR_WHEEL, SCALES,
    STANDARD_TUNING, STRING_COLORS, TUNINGS, find_fretboard_positions, fret_to_midi, get_note_swatch,
    get_string_swatch, midi_to_note_name, midi_to_treble_staff_position,
)
from .theme_fonts import FONTS, GoogleFontManager, THEME, Theme
from .components import (
    draw_beat_timeline_scrubber, draw_chord_diagram_card, draw_chord_progression_strip, draw_color_wheel_legend,
    draw_fretboard_visualizer, draw_header_banner, draw_legend_strip, draw_synced_sheet_and_tab,
)
from .storyboard import (
    export_playthrough_frames, render_chord_library_sheet, render_color_reference_sheet,
    render_playthrough_frame, render_scale_fretboard_sheet, render_storyboard_sheet,
)

__all__ = [
    "CHORD_LIBRARY",
    "ChordVoicing",
    "ColorSwatch",
    "FONTS",
    "GoogleFontManager",
    "GuitarNoteEvent",
    "GuitarPhrase",
    "NOTE_COLOR_WHEEL",
    "SCALES",
    "STANDARD_TUNING",
    "STRING_COLORS",
    "THEME",
    "TUNINGS",
    "Theme",
    "draw_beat_timeline_scrubber",
    "draw_chord_diagram_card",
    "draw_chord_progression_strip",
    "draw_color_wheel_legend",
    "draw_fretboard_visualizer",
    "draw_header_banner",
    "draw_legend_strip",
    "draw_synced_sheet_and_tab",
    "export_playthrough_frames",
    "find_fretboard_positions",
    "fret_to_midi",
    "get_note_swatch",
    "get_string_swatch",
    "midi_to_note_name",
    "midi_to_treble_staff_position",
    "render_chord_library_sheet",
    "render_color_reference_sheet",
    "render_playthrough_frame",
    "render_scale_fretboard_sheet",
    "render_storyboard_sheet",
]
```

#### 2. `guitar_viz/music_theory.py`

```python
"""
music_theory.py
---------------
Pitch math, standard/alternate guitar tunings, diatonic staff step & key-signature
calculations, chord/scale library, and the equidistant 12-note Color Wheel + 6-String colors.
"""

from __future__ import annotations
import math
import colorsys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Standard guitar tuning from string 1 (top / thinnest) to string 6 (bottom / thickest)
# Stored as MIDI pitches: e4=64, B3=59, G3=55, D3=50, A2=45, E2=40
STANDARD_TUNING = [64, 59, 55, 50, 45, 40]
TUNING_LABELS_STD = ["1 e", "2 B", "3 G", "4 D", "5 A", "6 E"]

TUNINGS: Dict[str, List[int]] = {
    "Standard (EADGBE)": [64, 59, 55, 50, 45, 40],
    "Drop D (DADGBE)": [64, 59, 55, 50, 45, 38],
    "Half-Step Down (Eb)": [63, 58, 54, 49, 44, 39],
    "DADGAD": [62, 57, 55, 50, 45, 38],
    "Open G (DGDGBD)": [62, 59, 55, 50, 43, 38],
}

# Key signature definitions: (num_accidentals, kind, affected_pitch_classes, letter_map)
# Positive count = sharps in order F C G D A E B
# Negative count = flats in order B E A D G C F
SHARP_ORDER_LETTERS = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER_LETTERS = ["B", "E", "A", "D", "G", "C", "F"]

# Treble clef key signature staff diatonic steps (where C4=0, E4=2, F5=10)
TREBLE_SHARP_STEPS = [10, 7, 11, 8, 5, 9, 6]   # F5, C5, G5, D5, A4, E5, B4
TREBLE_FLAT_STEPS = [6, 9, 5, 8, 4, 7, 3]     # B4, E5, A4, D5, G4, C5, F4

KEY_SIGNATURES: Dict[str, int] = {
    "C": 0, "Am": 0,
    "G": 1, "Em": 1,
    "D": 2, "Bm": 2,
    "A": 3, "F#m": 3,
    "E": 4, "C#m": 4,
    "B": 5, "G#m": 5,
    "F#": 6, "D#m": 6,
    "C#": 7, "A#m": 7,
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
    "Eb": -3, "Cm": -3,
    "Ab": -4, "Fm": -4,
    "Db": -5, "Bbm": -5,
    "Gb": -6, "Ebm": -6,
}

# Diatonic letter index (0=C, 1=D, 2=E, 3=F, 4=G, 5=A, 6=B) -> semitone offset from C
LETTER_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_TO_DIATONIC_SHARP = [
    (0, ""), (0, "#"), (1, ""), (1, "#"), (2, ""),
    (3, ""), (3, "#"), (4, ""), (4, "#"), (5, ""), (5, "#"), (6, ""),
]
PC_TO_DIATONIC_FLAT = [
    (0, ""), (1, "b"), (1, ""), (2, "b"), (2, ""),
    (3, ""), (4, "b"), (4, ""), (5, "b"), (5, ""), (6, "b"), (6, ""),
]


def _rgb_to_bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def _ryb_deg_to_hsv_deg(ryb_deg: float) -> float:
    """
    Smooth perceptual mapping around the 12-tone color wheel:
      C  (0 deg)   -> Red
      D  (60 deg)  -> Orange
      E  (120 deg) -> Yellow
      F# (180 deg) -> Emerald Green
      G  (210 deg) -> Teal/Cyan
      A  (270 deg) -> Cobalt Blue
      B  (330 deg) -> Magenta/Rose
    """
    anchors = [
        (0.0, 0.0),      # C: Red
        (30.0, 14.0),    # C#: Red-Orange
        (60.0, 28.0),    # D: Orange
        (90.0, 42.0),    # D#: Yellow-Orange / Amber
        (120.0, 56.0),   # E: Yellow
        (150.0, 88.0),   # F: Chartreuse / Lime
        (180.0, 138.0),  # F#: Emerald Green
        (210.0, 176.0),  # G: Teal / Cyan
        (240.0, 204.0),  # G#: Sky Blue
        (270.0, 228.0),  # A: Cobalt Blue
        (300.0, 268.0),  # A#: Violet / Purple
        (330.0, 322.0),  # B: Magenta / Rose
        (360.0, 360.0),
    ]
    d = ryb_deg % 360.0
    for i in range(len(anchors) - 1):
        x0, y0 = anchors[i]
        x1, y1 = anchors[i + 1]
        if x0 <= d <= x1:
            t = (d - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return 0.0


def _rel_luminance(rgb: Tuple[int, int, int]) -> float:
    def f(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2])


def contrast_ratio_with_black(rgb: Tuple[int, int, int], ink_rgb=(17, 17, 17)) -> float:
    l1 = _rel_luminance(rgb)
    l2 = _rel_luminance(ink_rgb)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


@dataclass(frozen=True)
class ColorSwatch:
    name: str
    fill_bgr: Tuple[int, int, int]
    border_bgr: Tuple[int, int, int]
    soft_bgr: Tuple[int, int, int]
    hue_deg: float


def build_note_color_wheel() -> List[ColorSwatch]:
    """
    Build equidistant 12-tone color wheel (0=C=Red, 30=C#=Red-Orange, 60=D=Orange,
    90=D#=Amber, 120=E=Yellow, ... 330=B=Magenta) calibrated so black #111111 text
    maintains >= 8.0 WCAG contrast on every note badge.
    """
    swatches: List[ColorSwatch] = []
    for pc in range(12):
        ryb_deg = pc * 30.0
        hsv_h = _ryb_deg_to_hsv_deg(ryb_deg) / 360.0
        s = 0.56
        v = 0.99
        rgb_fill = (255, 255, 255)
        while s >= 0.20:
            r, g, b = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, s, v)]
            rgb_fill = (r, g, b)
            if contrast_ratio_with_black(rgb_fill) >= 8.0:
                break
            s -= 0.02
        br, bg, bb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.86, 0.74)]
        sr, sg, sb = [int(round(c * 255)) for c in colorsys.hsv_to_rgb(hsv_h, 0.22, 0.99)]
        swatches.append(
            ColorSwatch( name=NOTE_NAMES_SHARP[pc], fill_bgr=_rgb_to_bgr(rgb_fill),
            border_bgr=_rgb_to_bgr((br, bg, bb)), soft_bgr=_rgb_to_bgr((sr, sg, sb)), hue_deg=ryb_deg, )
        )
    return swatches


NOTE_COLOR_WHEEL: List[ColorSwatch] = build_note_color_wheel()


# 6 Guitar Strings: distinct bright fills (CR >= 8.0 for black font) + rich rail colors
# Order: string_idx 0 (high e / string 1) down to string_idx 5 (low E / string 6)
STRING_COLORS: List[ColorSwatch] = [
    ColorSwatch("1 e", _rgb_to_bgr((212, 168, 255)), _rgb_to_bgr((122, 54, 202)), _rgb_to_bgr((242, 232, 255)), 270.0),
    ColorSwatch("2 B", _rgb_to_bgr((132, 244, 168)), _rgb_to_bgr((28, 152, 76)), _rgb_to_bgr((226, 252, 235)), 140.0),
    ColorSwatch("3 G", _rgb_to_bgr((255, 178, 108)), _rgb_to_bgr((202, 84, 16)), _rgb_to_bgr((255, 238, 220)), 28.0),
    ColorSwatch("4 D", _rgb_to_bgr((126, 206, 255)), _rgb_to_bgr((24, 114, 204)), _rgb_to_bgr((224, 243, 255)), 204.0),
    ColorSwatch("5 A", _rgb_to_bgr((252, 224, 104)), _rgb_to_bgr((178, 124, 10)), _rgb_to_bgr((255, 248, 214)), 48.0),
    ColorSwatch("6 E", _rgb_to_bgr((255, 138, 138)), _rgb_to_bgr((192, 34, 34)), _rgb_to_bgr((255, 228, 228)), 0.0),
]


def get_note_swatch(midi_or_pc: int) -> ColorSwatch:
    return NOTE_COLOR_WHEEL[midi_or_pc % 12]


def get_string_swatch(string_idx: int) -> ColorSwatch:
    return STRING_COLORS[max(0, min(5, string_idx))]


def fret_to_midi(string_idx: int, fret: int, tuning: List[int] = STANDARD_TUNING) -> int:
    return tuning[string_idx] + fret


def midi_to_note_name(midi: int, prefer_flats: bool = False, with_octave: bool = False) -> str:
    pc = midi % 12
    name = NOTE_NAMES_FLAT[pc] if prefer_flats else NOTE_NAMES_SHARP[pc]
    if with_octave:
        octave = (midi // 12) - 1
        return f"{name}{octave}"
    return name


def key_accidental_map(key_sig: str) -> Dict[str, str]:
    """Return map from letter ('A'..'G') to default accidental ('', '#', 'b') in key_sig."""
    count = KEY_SIGNATURES.get(key_sig, 0)
    res = {ch: "" for ch in "CDEFGAB"}
    if count > 0:
        for ch in SHARP_ORDER_LETTERS[:count]:
            res[ch] = "#"
    elif count < 0:
        for ch in FLAT_ORDER_LETTERS[:-count]:
            res[ch] = "b"
    return res


def midi_to_treble_staff_position(
    sounding_midi: int,
    key_sig: str = "C",
    prefer_flats: Optional[bool] = None,
) -> Tuple[int, str]:
    """
    Convert concert sounding MIDI pitch to standard guitar written treble-staff position
    (written 1 octave higher than sounding pitch).
    Returns (diatonic_step_from_C4, displayed_accidental) where:
      step 0 = C4 (1 ledger below staff), step 2 = E4 (bottom staff line),
      step 6 = B4 (middle line), step 10 = F5 (top staff line),
      displayed_accidental in {"", "#", "b", "n"} (where "n" = natural sign).
    """
    written_midi = sounding_midi + 12
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(key_sig, 0) < 0

    octave = (written_midi // 12) - 1
    pc = written_midi % 12
    letter_idx, note_acc = (PC_TO_DIATONIC_FLAT[pc] if prefer_flats else PC_TO_DIATONIC_SHARP[pc])
    letter_name = "CDEFGAB"[letter_idx]

    # Diatonic step where C4 = 0
    step = (octave - 4) * 7 + letter_idx

    key_map = key_accidental_map(key_sig)
    key_acc = key_map[letter_name]

    if note_acc == key_acc:
        shown_acc = ""
    elif note_acc == "" and key_acc != "":
        shown_acc = "n"
    else:
        shown_acc = note_acc
    return step, shown_acc


def find_fretboard_positions(
    target_pcs: List[int],
    tuning: List[int] = STANDARD_TUNING,
    fret_min: int = 0,
    fret_max: int = 15,
) -> List[Tuple[int, int, int]]:
    """Return all (string_idx, fret, midi) on fretboard whose pitch class is in target_pcs."""
    pc_set = {pc % 12 for pc in target_pcs}
    out: List[Tuple[int, int, int]] = []
    for s_idx, open_midi in enumerate(tuning):
        for f in range(fret_min, fret_max + 1):
            m = open_midi + f
            if (m % 12) in pc_set:
                out.append((s_idx, f, m))
    return out


# Scales (semitone intervals from root)
SCALES: Dict[str, Tuple[List[int], List[str]]] = {
    "Minor Pentatonic": ([0, 3, 5, 7, 10], ["R", "b3", "4", "5", "b7"]),
    "Blues Scale": ([0, 3, 5, 6, 7, 10], ["R", "b3", "4", "b5", "5", "b7"]),
    "Major Scale": ([0, 2, 4, 5, 7, 9, 11], ["R", "2", "3", "4", "5", "6", "7"]),
    "Natural Minor": ([0, 2, 3, 5, 7, 8, 10], ["R", "2", "b3", "4", "5", "b6", "b7"]),
    "Dorian": ([0, 2, 3, 5, 7, 9, 10], ["R", "2", "b3", "4", "5", "6", "b7"]),
    "Mixolydian": ([0, 2, 4, 5, 7, 9, 10], ["R", "2", "3", "4", "5", "6", "b7"]),
    "Major Pentatonic": ([0, 2, 4, 7, 9], ["R", "2", "3", "5", "6"]),
}


@dataclass
class ChordVoicing:
    name: str
    # frets from string 6 (low E) to string 1 (high e), None = muted (X), 0 = open (O)
    frets_6_to_1: List[Optional[int]]
    # fingers from string 6 to string 1 (0 = open/muted, 1=index, 2=middle, 3=ring, 4=pinky)
    fingers_6_to_1: List[int]
    root_pc: int
    intervals: str = ""
    base_fret: int = 1
    barre: Optional[Tuple[int, int, int]] = None  # (fret, from_str_6to1_idx, to_str_6to1_idx)
    strum_pattern: str = ""  # e.g. "D - D U - U D U"

    def to_string_indexed(self) -> List[Tuple[int, Optional[int], int]]:
        """Return list of (string_idx_0_high_to_5_low, fret_or_None, finger)."""
        res = []
        for idx_low in range(6):
            s_idx = 5 - idx_low
            res.append((s_idx, self.frets_6_to_1[idx_low], self.fingers_6_to_1[idx_low]))
        return res


CHORD_LIBRARY: Dict[str, ChordVoicing] = {
    "C": ChordVoicing("C Major", [None, 3, 2, 0, 1, 0], [0, 3, 2, 0, 1, 0], 0, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "G": ChordVoicing("G Major", [3, 2, 0, 0, 3, 3], [2, 1, 0, 0, 3, 4], 7, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "D": ChordVoicing("D Major", [None, None, 0, 2, 3, 2], [0, 0, 0, 1, 3, 2], 2, "R - 3 - 5", 1, None, "D D U U D U"),
    "A": ChordVoicing("A Major", [None, 0, 2, 2, 2, 0], [0, 0, 1, 2, 3, 0], 9, "R - 3 - 5", 1, None, "D - D U - U D U"),
    "E": ChordVoicing("E Major", [0, 2, 2, 1, 0, 0], [0, 2, 3, 1, 0, 0], 4, "R - 3 - 5", 1, None, "D - D U D U"),
    "F": ChordVoicing("F Major", [1, 3, 3, 2, 1, 1], [1, 3, 4, 2, 1, 1], 5, "R - 3 - 5", 1, (1, 0, 5), "D - D U - U D U"),
    "Am": ChordVoicing("A Minor", [None, 0, 2, 2, 1, 0], [0, 0, 2, 3, 1, 0], 9, "R - b3 - 5", 1, None, "D - D U - U D U"),
    "Em": ChordVoicing("E Minor", [0, 2, 2, 0, 0, 0], [0, 2, 3, 0, 0, 0], 4, "R - b3 - 5", 1, None, "D - D U - U D U"),
    "Dm": ChordVoicing("D Minor", [None, None, 0, 2, 3, 1], [0, 0, 0, 2, 3, 1], 2, "R - b3 - 5", 1, None, "D D U U D U"),
    "Bm": ChordVoicing("B Minor", [None, 2, 4, 4, 3, 2], [0, 1, 3, 4, 2, 1], 11, "R - b3 - 5", 2, (2, 1, 5), "D - D U D U"),
    "Am7": ChordVoicing("A Minor 7", [None, 0, 2, 0, 1, 0], [0, 0, 2, 0, 1, 0], 9, "R - b3 - 5 - b7", 1, None, "D - D U - U D U"),
    "G7": ChordVoicing("G Dominant 7", [3, 2, 0, 0, 0, 1], [3, 2, 0, 0, 0, 1], 7, "R - 3 - 5 - b7", 1, None, "D - D U D U"),
    "D7": ChordVoicing("D Dominant 7", [None, None, 0, 2, 1, 2], [0, 0, 0, 2, 1, 3], 2, "R - 3 - 5 - b7", 1, None, "D D U U D U"),
    "E7#9": ChordVoicing("E7#9 (Hendrix)", [None, 7, 6, 7, 8, None], [0, 2, 1, 3, 4, 0], 4, "R - 3 - b7 - #9", 6, None, "D x D U x D"),
    "Cadd9": ChordVoicing("Cadd9", [None, 3, 2, 0, 3, 0], [0, 2, 1, 0, 3, 0], 0, "R - 3 - 5 - 9", 1, None, "D - D U - U D U"),
    "A5": ChordVoicing("A5 Power", [None, 0, 2, 2, None, None], [0, 0, 1, 3, 0, 0], 9, "R - 5", 1, None, "D D D D (P.M.)"),
    "E5": ChordVoicing("E5 Power", [0, 2, 2, None, None, None], [0, 1, 3, 0, 0, 0], 4, "R - 5", 1, None, "D D D D (P.M.)"),
    "D5": ChordVoicing("D5 Power", [None, None, 0, 2, 3, None], [0, 0, 0, 1, 3, 0], 2, "R - 5", 1, None, "D D D D (P.M.)"),
    "C5": ChordVoicing("C5 Power", [None, 3, 5, 5, None, None], [0, 1, 3, 4, 0, 0], 0, "R - 5", 3, None, "D D D D (P.M.)"),
    "Em7": ChordVoicing("E Minor 7", [0, 2, 2, 0, 3, 0], [0, 1, 2, 0, 3, 0], 4, "R - b3 - 5 - b7", 1, None, "D - D U - U D U"),
    "Cmaj7": ChordVoicing("C Major 7", [None, 3, 2, 0, 0, 0], [0, 3, 2, 0, 0, 0], 0, "R - 3 - 5 - 7", 1, None, "D - D U - U D U"),
    "Fmaj7": ChordVoicing("F Major 7", [None, None, 3, 2, 1, 0], [0, 0, 3, 2, 1, 0], 5, "R - 3 - 5 - 7", 1, None, "D - D U - U D U"),
    "G5": ChordVoicing("G5 Power", [3, 5, 5, None, None, None], [1, 3, 4, 0, 0, 0], 7, "R - 5", 3, None, "D D D D"),
}


@dataclass
class GuitarNoteEvent:
    start_beat: float
    duration_beats: float
    string_idx: int          # 0 = high e (string 1), 5 = low E (string 6)
    fret: int                # 0..24 (-1 = muted percussive X)
    technique: str = ""      # "", "bend_full", "bend_half", "vibrato", "slide_up", "slide_down", "hammer", "pull", "palm_mute", "harmonic", "let_ring"
    target_fret: Optional[int] = None
    finger: Optional[int] = None
    chord_label: str = ""
    cue: str = ""

    def sounding_midi(self, tuning: List[int] = STANDARD_TUNING) -> int:
        f = max(0, self.fret)
        return fret_to_midi(self.string_idx, f, tuning)


@dataclass
class GuitarPhrase:
    title: str
    subtitle: str = ""
    tempo_bpm: int = 112
    time_sig: Tuple[int, int] = (4, 4)
    key_sig: str = "Am"
    prefer_flats: Optional[bool] = None
    tuning: List[int] = field(default_factory=lambda: list(STANDARD_TUNING))
    tuning_name: str = "Standard (EADGBE)"
    events: List[GuitarNoteEvent] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    @property
    def beats_per_bar(self) -> float:
        num, den = self.time_sig
        return num * (4.0 / den)

    @property
    def total_beats(self) -> float:
        if not self.events:
            return self.beats_per_bar
        end = max(e.start_beat + e.duration_beats for e in self.events)
        bpb = self.beats_per_bar
        bars = max(1, int(math.ceil((end - 1e-6) / bpb)))
        return bars * bpb
```

#### 3. `guitar_viz/theme_fonts.py`

```python
"""
theme_fonts.py
--------------
High-contrast daylight (pure white & jet-black) theme palette, rounded OpenCV
drawing primitives, and Google Fonts TTF loader with crisp anti-aliased rendering.
"""

from __future__ import annotations
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


@dataclass(frozen=True)
class Theme:
    # Crisp daylight white & black palette (BGR tuples for OpenCV)
    bg_white: Tuple[int, int, int] = (255, 255, 255)
    card_bg: Tuple[int, int, int] = (252, 253, 255)
    panel_subtle: Tuple[int, int, int] = (245, 247, 250)
    header_tint: Tuple[int, int, int] = (248, 250, 253)

    ink_black: Tuple[int, int, int] = (18, 18, 22)
    ink_dark: Tuple[int, int, int] = (34, 38, 46)
    ink_muted: Tuple[int, int, int] = (92, 100, 114)
    ink_faint: Tuple[int, int, int] = (145, 152, 166)

    border_light: Tuple[int, int, int] = (218, 224, 234)
    border_medium: Tuple[int, int, int] = (176, 184, 198)
    border_dark: Tuple[int, int, int] = (32, 36, 44)

    staff_line: Tuple[int, int, int] = (46, 50, 58)
    beat_grid: Tuple[int, int, int] = (228, 232, 240)
    bar_line: Tuple[int, int, int] = (24, 26, 32)

    # Playhead cursor: crisp Royal Cobalt Blue (vivid on white)
    playhead_bgr: Tuple[int, int, int] = (224, 88, 24)
    playhead_band_bgr: Tuple[int, int, int] = (252, 238, 220)
    playhead_badge_fill: Tuple[int, int, int] = (255, 232, 185)  # warm gold pill, black font!

    # Bright light maple fretboard (no dark/muddy backgrounds!)
    fretboard_wood: Tuple[int, int, int] = (234, 247, 252)       # RGB(252, 247, 234)
    fretboard_wood_alt: Tuple[int, int, int] = (226, 241, 248)
    fretboard_border: Tuple[int, int, int] = (165, 186, 202)
    fretboard_nut: Tuple[int, int, int] = (44, 48, 56)
    fretboard_wire: Tuple[int, int, int] = (166, 174, 186)
    fretboard_inlay: Tuple[int, int, int] = (194, 208, 218)


THEME = Theme()


# Google Fonts families & weights + system TTF fallbacks
GOOGLE_FONT_SPECS = {
    "display": ("Space Grotesk", "700", "SpaceGrotesk-Bold.ttf"),
    "display_med": ("Space Grotesk", "500", "SpaceGrotesk-Medium.ttf"),
    "sans": ("Inter", "400", "Inter-Regular.ttf"),
    "sans_semi": ("Inter", "600", "Inter-SemiBold.ttf"),
    "sans_bold": ("Inter", "700", "Inter-Bold.ttf"),
    "mono": ("JetBrains Mono", "500", "JetBrainsMono-Medium.ttf"),
    "mono_bold": ("JetBrains Mono", "700", "JetBrainsMono-Bold.ttf"),
    "serif": ("Merriweather", "700", "Merriweather-Bold.ttf"),
}

SYSTEM_FONT_CANDIDATES = {
    "display": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "display_med": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ],
    "sans_semi": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
    ],
    "serif": [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    ],
}


class GoogleFontManager:
    """
    Loads Google Fonts TTF files (cached locally) when online, with automatic
    fallback to crisp local system TTFs and OpenCV vector fonts.
    """

    def __init__(self, cache_dir: Optional[str] = None, allow_download: bool = True):
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "guitar_viz_fonts")
        self.cache_dir = cache_dir
        self.allow_download = allow_download
        self._resolved_paths: Dict[str, Optional[str]] = {}
        self._pil_cache: Dict[Tuple[str, int], object] = {}
        self._download_attempted = False

    def _fetch_google_font_ttf(self, family: str, weight: str, filename: str) -> Optional[str]:
        os.makedirs(self.cache_dir, exist_ok=True)
        out_path = os.path.join(self.cache_dir, filename)
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 4000:
            return out_path
        if not self.allow_download:
            return None
        try:
            q_family = family.replace(" ", "+")
            css_url = f"https://fonts.googleapis.com/css2?family={q_family}:wght@{weight}"
            req = urllib.request.Request(css_url, headers={"User-Agent": "Mozilla/4.0 (compatible; MSIE 6.0; Windows NT 5.1)"},)
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                css_text = resp.read().decode("utf-8", errors="ignore")
            m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css_text)
            if not m:
                return None
            ttf_url = m.group(1)
            req2 = urllib.request.Request(ttf_url, headers={"User-Agent": "Mozilla/4.0"})
            with urllib.request.urlopen(req2, timeout=6.0) as resp2:
                data = resp2.read()
            if len(data) > 4000:
                with open(out_path, "wb") as fh:
                    fh.write(data)
                return out_path
        except Exception:
            return None
        return None

    def resolve_font_path(self, role: str) -> Optional[str]:
        if role in self._resolved_paths:
            return self._resolved_paths[role]

        # 1. Check cached Google Font first (or download if online)
        spec = GOOGLE_FONT_SPECS.get(role)
        if spec:
            family, weight, fname = spec
            cached = os.path.join(self.cache_dir, fname)
            if os.path.isfile(cached) and os.path.getsize(cached) > 4000:
                self._resolved_paths[role] = cached
                return cached
            if self.allow_download:
                fetched = self._fetch_google_font_ttf(family, weight, fname)
                if fetched:
                    self._resolved_paths[role] = fetched
                    return fetched
                # Avoid repeatedly blocking on offline timeouts
                self.allow_download = False

        # 2. Fallback to crisp system TTFs
        for cand in SYSTEM_FONT_CANDIDATES.get(role, []):
            if os.path.isfile(cand):
                self._resolved_paths[role] = cand
                return cand
        self._resolved_paths[role] = None
        return None

    def get_pil_font(self, role: str, size: int):
        if not HAS_PIL:
            return None
        key = (role, int(size))
        if key in self._pil_cache:
            return self._pil_cache[key]
        path = self.resolve_font_path(role)
        if path:
            font = ImageFont.truetype(path, int(size))
        else:
            font = ImageFont.load_default()
        self._pil_cache[key] = font
        return font

    def measure_text(self, text: str, role: str = "sans", size: int = 20) -> Tuple[int, int]:
        if not text:
            return (0, 0)
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (10, 10))
            draw = ImageDraw.Draw(dummy)
            bbox = draw.textbbox((0, 0), text, font=font)
            return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        scale = size / 24.0
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, max(1, int(round(scale * 1.5))))
        return w, h

    def draw_text(
        self,
        canvas: np.ndarray,
        text: str,
        pos: Tuple[float, float],
        role: str = "sans",
        size: int = 20,
        color_bgr: Tuple[int, int, int] = THEME.ink_black,
        anchor: str = "tl",
    ) -> Tuple[int, int, int, int]:
        """
        Render crisp anti-aliased text onto an OpenCV BGR canvas.
        anchor: two chars [v][h] where v in {t,m,b} and h in {l,c,r}, e.g. 'tl', 'mc', 'bc'.
        Returns (x0, y0, x1, y1) bounding box drawn.
        """
        if not text:
            x, y = int(round(pos[0])), int(round(pos[1]))
            return (x, y, x, y)

        x, y = float(pos[0]), float(pos[1])
        if HAS_PIL:
            font = self.get_pil_font(role, size)
            dummy = Image.new("L", (4, 4))
            d_draw = ImageDraw.Draw(dummy)
            bbox = d_draw.textbbox((0, 0), text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])

            v_char = anchor[0] if len(anchor) >= 2 else "t"
            h_char = anchor[1] if len(anchor) >= 2 else "l"

            if h_char == "l":
                ox = x
            elif h_char == "c":
                ox = x - tw / 2.0
            else:
                ox = x - tw

            if v_char == "t":
                oy = y
            elif v_char == "m":
                oy = y - th / 2.0
            else:
                oy = y - th

            pad = 4
            ix0 = int(np.floor(ox)) - pad
            iy0 = int(np.floor(oy)) - pad
            ix1 = ix0 + tw + 2 * pad
            iy1 = iy0 + th + 2 * pad

            H, W = canvas.shape[:2]
            cx0 = max(0, ix0)
            cy0 = max(0, iy0)
            cx1 = min(W, ix1)
            cy1 = min(H, iy1)
            if cx1 <= cx0 or cy1 <= cy0:
                return (ix0, iy0, ix1, iy1)

            patch_w = ix1 - ix0
            patch_h = iy1 - iy0
            mask_img = Image.new("L", (patch_w, patch_h), 0)
            m_draw = ImageDraw.Draw(mask_img)
            # Offset by -bbox[0], -bbox[1] so tight visual box aligns cleanly with (ox, oy)
            m_draw.text((pad - bbox[0] + (ox - int(np.floor(ox))), pad - bbox[1] + (oy - int(np.floor(oy)))), text, font=font, fill=255)
            alpha = np.array(mask_img, dtype=np.float32) / 255.0

            sub_alpha = alpha[(cy0 - iy0):(cy1 - iy0), (cx0 - ix0):(cx1 - ix0)][..., None]
            roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
            blended = roi * (1.0 - sub_alpha) + col * sub_alpha
            canvas[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
            return (int(round(ox)), int(round(oy)), int(round(ox + tw)), int(round(oy + th)))

        # OpenCV fallback if PIL is missing
        scale = size / 24.0
        thick = max(1, int(round(scale * 1.6)))
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        v_char = anchor[0] if len(anchor) >= 2 else "t"
        h_char = anchor[1] if len(anchor) >= 2 else "l"
        ox = x if h_char == "l" else (x - tw / 2.0 if h_char == "c" else x - tw)
        oy = y + th if v_char == "t" else (y + th / 2.0 if v_char == "m" else y)
        cv2.putText(canvas, text, (int(round(ox)), int(round(oy))), cv2.FONT_HERSHEY_DUPLEX, scale, color_bgr, thick, cv2.LINE_AA)
        return (int(round(ox)), int(round(oy - th)), int(round(ox + tw)), int(round(oy)))


FONTS = GoogleFontManager()


def draw_rounded_rect(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    radius: int,
    fill_bgr: Optional[Tuple[int, int, int]] = None,
    border_bgr: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
    alpha: float = 1.0,
) -> None:
    """Draw a smooth anti-aliased rounded rectangle (x, y, w, h) onto BGR canvas."""
    x, y, w, h = [int(round(v)) for v in rect]
    if w <= 0 or h <= 0:
        return
    r = max(0, min(int(radius), w // 2, h // 2))

    # Build polygon points approximating rounded corners cleanly for LINE_AA fill/stroke
    pts = []
    if r == 0:
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    else:
        corners = [
            (x + w - r, y + r, -90, 0),
            (x + w - r, y + h - r, 0, 90),
            (x + r, y + h - r, 90, 180),
            (x + r, y + r, 180, 270),
        ]
        for cx, cy, a0, a1 in corners:
            for deg in np.linspace(a0, a1, 16):
                rad = np.deg2rad(deg)
                pts.append((int(round(cx + r * np.cos(rad))), int(round(cy + r * np.sin(rad)))))
    poly = np.array(pts, dtype=np.int32)

    if fill_bgr is not None:
        if alpha >= 0.999:
            cv2.fillPoly(canvas, [poly], fill_bgr, cv2.LINE_AA)
        else:
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(canvas.shape[1], x + w + 1), min(canvas.shape[0], y + h + 1)
            if x1 > x0 and y1 > y0:
                overlay = canvas[y0:y1, x0:x1].copy()
                shifted = poly - np.array([[x0, y0]], dtype=np.int32)
                cv2.fillPoly(overlay, [shifted], fill_bgr, cv2.LINE_AA)
                canvas[y0:y1, x0:x1] = cv2.addWeighted(overlay, alpha, canvas[y0:y1, x0:x1], 1.0 - alpha, 0)

    if border_bgr is not None and thickness > 0:
        cv2.polylines(canvas, [poly], True, border_bgr, thickness, cv2.LINE_AA)


def draw_pill_badge(
    canvas: np.ndarray,
    center: Tuple[float, float],
    text: str,
    fill_bgr: Tuple[int, int, int],
    border_bgr: Tuple[int, int, int],
    text_bgr: Tuple[int, int, int] = THEME.ink_black,
    role: str = "sans_bold",
    font_size: int = 18,
    pad_x: int = 12,
    pad_y: int = 6,
    border_thickness: int = 2,
    min_width: int = 0,
    radius: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Draw a centered pill badge with crisp black text and return its (x, y, w, h)."""
    tw, th = FONTS.measure_text(text, role=role, size=font_size)
    w = max(min_width, tw + 2 * pad_x)
    h = th + 2 * pad_y
    x = int(round(center[0] - w / 2.0))
    y = int(round(center[1] - h / 2.0))
    r = h // 2 if radius is None else radius
    draw_rounded_rect(canvas, (x, y, w, h), r, fill_bgr=fill_bgr, border_bgr=border_bgr, thickness=border_thickness)
    FONTS.draw_text(canvas, text, (center[0], center[1]), role=role, size=font_size, color_bgr=text_bgr, anchor="mc")
    return (x, y, w, h)
```

#### 4. `guitar_viz/music_symbols.py`

```python
"""
music_symbols.py
----------------
Anti-aliased vector music engraving symbols rendered purely with OpenCV + NumPy:
Treble Clef (8vb), Sharps/Flats/Naturals, Tilted Noteheads, Stems, Beams, Flags,
Rests, Ties/Slurs, Bends, Slides, and Vibrato markings.
"""

from __future__ import annotations
from typing import List, Optional, Tuple
import cv2
import numpy as np

from .theme_fonts import FONTS, THEME


def _eval_cubic_bezier(p0, p1, p2, p3, n: int = 24) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = (
        ((1 - t) ** 3) * np.array(p0, dtype=np.float32)
        + 3 * ((1 - t) ** 2) * t * np.array(p1, dtype=np.float32)
        + 3 * (1 - t) * (t ** 2) * np.array(p2, dtype=np.float32) + (t ** 3) * np.array(p3, dtype=np.float32)
    )
    return np.round(pts).astype(np.int32)


def draw_treble_clef(
    canvas: np.ndarray,
    cx: float,
    staff_bottom_y: float,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
    show_8vb: bool = True,
) -> None:
    """
    Draw a crisp, well-proportioned Treble Clef centered horizontally at cx.
    staff_bottom_y is the bottom line (E4), staff_sp is distance between staff lines.
    """
    s = float(staff_sp)
    y_g4 = staff_bottom_y - s          # 2nd line (G4) — spiral target
    y_b4 = staff_bottom_y - 2.0 * s    # 3rd line
    y_d5 = staff_bottom_y - 3.0 * s    # 4th line
    y_f5 = staff_bottom_y - 4.0 * s    # top line

    # Spiral around G4 -> up to top crest -> sweeping down through center -> bottom hook
    segs = [
        # Inner G4 spiral start (slightly right of center, curving around G4)
        _eval_cubic_bezier((cx - 0.10 * s, y_g4 + 0.15 * s), (cx - 0.10 * s, y_g4 - 0.55 * s), (cx + 0.72 * s, y_g4 - 0.55 * s), (cx + 0.75 * s, y_g4 + 0.08 * s), 20),
        _eval_cubic_bezier((cx + 0.75 * s, y_g4 + 0.08 * s), (cx + 0.78 * s, y_g4 + 0.95 * s), (cx - 0.88 * s, y_g4 + 0.95 * s), (cx - 0.92 * s, y_g4 - 0.05 * s), 22),
        _eval_cubic_bezier((cx - 0.92 * s, y_g4 - 0.05 * s), (cx - 0.96 * s, y_b4 - 0.55 * s), (cx + 0.72 * s, y_d5 - 0.75 * s), (cx + 0.58 * s, y_f5 - 0.85 * s), 24),
        # Top loop peaking above F5
        _eval_cubic_bezier((cx + 0.58 * s, y_f5 - 0.85 * s), (cx + 0.45 * s, y_f5 - 1.65 * s), (cx - 0.20 * s, y_f5 - 1.60 * s), (cx - 0.22 * s, y_f5 - 0.75 * s), 18),
        # Long descending spine down past bottom line E4
        _eval_cubic_bezier((cx - 0.22 * s, y_f5 - 0.75 * s), (cx - 0.20 * s, y_d5 + 0.2 * s), (cx + 0.14 * s, y_g4 + 0.6 * s), (cx + 0.20 * s, staff_bottom_y + 1.15 * s), 26),
        # Bottom tail hook curving left
        _eval_cubic_bezier((cx + 0.20 * s, staff_bottom_y + 1.15 * s), (cx + 0.24 * s, staff_bottom_y + 1.80 * s), (cx - 0.58 * s, staff_bottom_y + 1.75 * s), (cx - 0.62 * s, staff_bottom_y + 1.25 * s), 16),
    ]

    thick_main = max(2, int(round(s * 0.16)))
    thick_spine = max(2, int(round(s * 0.13)))
    for i, pts in enumerate(segs):
        th = thick_main if i in (0, 1, 2, 3) else thick_spine
        cv2.polylines(canvas, [pts], False, color_bgr, th, cv2.LINE_AA)

    # Bottom terminal dot
    dot_r = max(3, int(round(s * 0.22)))
    cv2.circle(canvas, (int(round(cx - 0.56 * s)), int(round(staff_bottom_y + 1.22 * s))), dot_r, color_bgr, -1, cv2.LINE_AA)

    # Standard guitar 8vb octave indicator below clef
    if show_8vb:
        FONTS.draw_text(
            canvas, "8", (cx - 0.05 * s, staff_bottom_y + 2.05 * s), role="serif",
            size=max(12, int(round(s * 0.85))), color_bgr=color_bgr, anchor="mc",
        )


def draw_accidental(
    canvas: np.ndarray,
    kind: str,
    cx: float,
    cy: float,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
) -> None:
    """Draw sharp ('#'), flat ('b'), or natural ('n') centered on note y."""
    if not kind:
        return
    s = float(staff_sp)
    lw = max(1, int(round(s * 0.10)))
    bar_lw = max(2, int(round(s * 0.20)))

    if kind == "#":
        dx = 0.22 * s
        dy = 0.72 * s
        cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx - dx), int(cy + dy)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - dy - 0.1 * s)), (int(cx + dx), int(cy + dy - 0.1 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy - 0.15 * s)), (int(cx + 0.44 * s), int(cy - 0.34 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - 0.44 * s), int(cy + 0.32 * s)), (int(cx + 0.44 * s), int(cy + 0.13 * s)), color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "b":
        sx = int(round(cx - 0.20 * s))
        cv2.line(canvas, (sx, int(round(cy - 1.15 * s))), (sx, int(round(cy + 0.45 * s))), color_bgr, lw + 1, cv2.LINE_AA)
        pts1 = _eval_cubic_bezier((sx, cy - 0.10 * s), (sx + 0.55 * s, cy - 0.55 * s), (sx + 0.65 * s, cy + 0.18 * s), (sx, cy + 0.45 * s), 16)
        cv2.polylines(canvas, [pts1], False, color_bgr, bar_lw, cv2.LINE_AA)
    elif kind == "n":
        dx = 0.22 * s
        cv2.line(canvas, (int(cx - dx), int(cy - 0.82 * s)), (int(cx - dx), int(cy + 0.32 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx + dx), int(cy - 0.32 * s)), (int(cx + dx), int(cy + 0.82 * s)), color_bgr, lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy - 0.20 * s)), (int(cx + dx), int(cy - 0.35 * s)), color_bgr, bar_lw, cv2.LINE_AA)
        cv2.line(canvas, (int(cx - dx), int(cy + 0.35 * s)), (int(cx + dx), int(cy + 0.20 * s)), color_bgr, bar_lw, cv2.LINE_AA)


def draw_notehead(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    staff_sp: float,
    fill_bgr: Tuple[int, int, int],
    border_bgr: Tuple[int, int, int],
    duration_beats: float,
    is_harmonic: bool = False,
    is_muted: bool = False,
    active: bool = False,
    note_label: str = "",
) -> Tuple[float, float]:
    """
    Draw an angled music notehead at (cx, cy).
    Returns (rx, ry) radii for stem attachment calculations.
    """
    s = float(staff_sp)
    rx = 0.66 * s
    ry = 0.46 * s
    ix, iy = int(round(cx)), int(round(cy))

    if active:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx + 6)), int(round(ry + 6))), -20.0, 0, 360, THEME.playhead_bgr, 3, cv2.LINE_AA,)

    if is_muted:
        d = int(round(0.48 * s))
        cv2.line(canvas, (ix - d, iy - d), (ix + d, iy + d), THEME.ink_black, 3, cv2.LINE_AA)
        cv2.line(canvas, (ix - d, iy + d), (ix + d, iy - d), THEME.ink_black, 3, cv2.LINE_AA)
        return (rx, ry)

    if is_harmonic:
        pts = np.array([
            [ix, int(round(cy - ry * 1.1))],
            [int(round(cx + rx * 1.05)), iy],
            [ix, int(round(cy + ry * 1.1))],
            [int(round(cx - rx * 1.05)), iy],
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], fill_bgr, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, THEME.ink_black, 2, cv2.LINE_AA)
        return (rx, ry)

    is_hollow = duration_beats >= 1.99
    if is_hollow:
        # Hollow half/whole notehead: colored outer ring + white inner oval
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx * 0.58)), int(round(ry * 0.44))), -20.0, 0, 360, THEME.bg_white, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)
    else:
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, fill_bgr, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (ix, iy), (int(round(rx)), int(round(ry))), -20.0, 0, 360, THEME.ink_black, 2, cv2.LINE_AA)

    if note_label and not is_hollow:
        FONTS.draw_text(
            canvas, note_label, (cx, cy), role="sans_bold", size=max(10, int(round(s * 0.56))),
            color_bgr=THEME.ink_black, anchor="mc",
        )

    return (rx, ry)


def draw_eighth_flag(
    canvas: np.ndarray,
    stem_x: float,
    stem_tip_y: float,
    stem_up: bool,
    num_flags: int,
    staff_sp: float,
    color_bgr: Tuple[int, int, int] = THEME.ink_black,
) -> None:
    s = float(staff_sp)
    thick = max(2, int(round(s * 0.18)))
    for i in range(num_flags):
        dy = i * 0.55 * s * (1 if stem_up else -1)
        y0 = stem_tip_y + dy
        if stem_up:
            pts = _eval_cubic_bezier(
                (stem_x, y0), (stem_x + 0.55 * s, y0 + 0.55 * s), (stem_x + 0.88 * s, y0 + 1.05 * s),
                (stem_x + 0.42 * s, y0 + 1.65 * s), 16,
            )
        else:
            pts = _eval_cubic_bezier(
                (stem_x, y0), (stem_x + 0.55 * s, y0 - 0.55 * s), (stem_x + 0.88 * s, y0 - 1.05 * s),
                (stem_x + 0.42 * s, y0 - 1.65 * s), 16,
            )
        cv2.polylines(canvas, [pts], False, color_bgr, thick, cv2.LINE_AA)


def draw_slur_arc(
    canvas: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    above: bool = True,
    label: str = "",
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
    thickness: int = 2,
) -> None:
    dx = max(12.0, abs(x1 - x0))
    arch = min(28.0, max(12.0, dx * 0.25)) * (-1.0 if above else 1.0)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0 + arch
    pts = _eval_cubic_bezier((x0, y0), (x0 + (x1 - x0) * 0.28, y0 + arch), (x0 + (x1 - x0) * 0.72, y1 + arch), (x1, y1), 20,)
    cv2.polylines(canvas, [pts], False, color_bgr, thickness, cv2.LINE_AA)
    if label:
        ly = cy - 10 if above else cy + 12
        FONTS.draw_text(canvas, label, (cx, ly), role="sans_bold", size=14, color_bgr=color_bgr, anchor="mc")


def draw_vibrato_wave(
    canvas: np.ndarray,
    x0: float,
    x1: float,
    y: float,
    amplitude: float = 4.0,
    period: float = 10.0,
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
) -> None:
    if x1 <= x0 + 6:
        return
    xs = np.linspace(x0, x1, max(16, int((x1 - x0) / 2.0)))
    ys = y + amplitude * np.sin((xs - x0) * (2.0 * np.pi / period))
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)


def draw_bend_arrow(
    canvas: np.ndarray,
    x: float,
    y_note: float,
    y_top: float,
    label: str = "full",
    color_bgr: Tuple[int, int, int] = THEME.ink_dark,
) -> None:
    """Draw a smooth upward guitar bend curve + arrowhead + label ('full', '1/2')."""
    pts = _eval_cubic_bezier((x + 14, y_note), (x + 28, y_note), (x + 32, (y_note + y_top) * 0.5), (x + 32, y_top + 6), 18,)
    cv2.polylines(canvas, [pts], False, color_bgr, 2, cv2.LINE_AA)
    tx, ty = int(round(x + 32)), int(round(y_top + 2))
    tri = np.array([[tx, ty], [tx - 6, ty + 10], [tx + 6, ty + 10]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], color_bgr, cv2.LINE_AA)
    if label:
        FONTS.draw_text(canvas, label, (tx, ty - 4), role="sans_bold", size=13, color_bgr=color_bgr, anchor="bc")
```

#### 5. `guitar_viz/components.py`

```python
"""
components.py
-------------
Modular, high-contrast, white-background OpenCV components for guitar visualization:
  - HeaderBanner
  - ColorWheelLegend (12-note equidistant wheel + 6-string color legend)
  - ChordDiagramCard & ChordProgressionStrip
  - SyncedSheetAndTabView (Sheet music + TAB + synchronized vertical playhead bar)
  - FretboardVisualizer (Horizontal neck synced to playhead + scale/solo overlays)
  - BeatTimelineScrubber
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .music_symbols import (
    draw_accidental, draw_bend_arrow, draw_eighth_flag, draw_notehead, draw_slur_arc, draw_treble_clef,
    draw_vibrato_wave,
)
from .music_theory import (
    CHORD_LIBRARY, ChordVoicing, GuitarNoteEvent, GuitarPhrase, KEY_SIGNATURES, NOTE_COLOR_WHEEL,
    STANDARD_TUNING, STRING_COLORS, TREBLE_FLAT_STEPS, TREBLE_SHARP_STEPS, TUNING_LABELS_STD,
    find_fretboard_positions, fret_to_midi, get_note_swatch, get_string_swatch, midi_to_note_name,
    midi_to_treble_staff_position,
)
from .theme_fonts import FONTS, THEME, draw_pill_badge, draw_rounded_rect


def _active_events_at_beat(
    events: Sequence[GuitarNoteEvent], playhead_beat: Optional[float]
) -> List[GuitarNoteEvent]:
    if playhead_beat is None:
        return []
    active = [
        ev for ev in events
        if ev.start_beat - 1e-4 <= playhead_beat < ev.start_beat + ev.duration_beats - 1e-4
    ]
    return active


def draw_header_banner(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    playhead_beat: Optional[float] = None,
    active_callout: str = "",
) -> None:
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2,)

    pad_x = 24
    FONTS.draw_text(canvas, phrase.title, (x + pad_x, y + 16), role="display", size=34, color_bgr=THEME.ink_black, anchor="tl",)
    if phrase.subtitle:
        FONTS.draw_text(canvas, phrase.subtitle, (x + pad_x, y + 58), role="sans", size=18, color_bgr=THEME.ink_muted, anchor="tl",)

    # Right-side metadata pills (black text on luminous pastel pills!)
    meta_items = [
        (f"TEMPO  {phrase.tempo_bpm} BPM", (222, 240, 255), (42, 120, 200)),
        (f"KEY  {phrase.key_sig}", (252, 238, 194), (186, 134, 18)),
        (f"TIME  {phrase.time_sig[0]}/{phrase.time_sig[1]}", (226, 250, 232), (38, 152, 76)),
        (phrase.tuning_name, (242, 234, 255), (124, 64, 198)),
    ]
    cur_rx = x + w - 20
    badge_y = y + 32
    for text, fill_rgb, border_rgb in reversed(meta_items):
        tw, _ = FONTS.measure_text(text, role="sans_bold", size=15)
        bw = tw + 24
        draw_pill_badge(
            canvas, (cur_rx - bw / 2.0, badge_y), text, fill_bgr=(fill_rgb[2], fill_rgb[1], fill_rgb[0]),
            border_bgr=(border_rgb[2], border_rgb[1], border_rgb[0]), text_bgr=THEME.ink_black,
            role="sans_bold", font_size=15, pad_x=12, pad_y=6, border_thickness=2,
        )
        cur_rx -= bw + 10

    # Active playhead callout bar on bottom-right of banner
    if playhead_beat is not None:
        bpb = phrase.beats_per_bar
        bar_num = int(playhead_beat // bpb) + 1
        beat_in_bar = (playhead_beat % bpb) + 1.0
        sec = (playhead_beat / max(1, phrase.tempo_bpm)) * 60.0
        status_text = f"BAR {bar_num}  •  BEAT {beat_in_bar:.2f}  ({sec:.2f}s)"
        if active_callout:
            status_text += f"   |   {active_callout}"
        tw, _ = FONTS.measure_text(status_text, role="mono_bold", size=16)
        bw = min(w - 40, tw + 30)
        draw_pill_badge(
            canvas, (x + w - 20 - bw / 2.0, y + h - 24), status_text, fill_bgr=THEME.playhead_badge_fill,
            border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=16, pad_x=14,
            pad_y=6, border_thickness=2,
        )


def draw_color_wheel_legend(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    show_strings: bool = True,
    show_techniques: bool = True,
) -> None:
    """
    Draw the full 12-tone equidistant Chromatic Color Wheel (C=Red, D=Orange, E=Yellow...)
    plus 6-String Color Legend & Technique Key.
    """
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2,)

    # Left section: Circular 12-wedge Chromatic Color Wheel
    wheel_area_w = min(int(w * 0.44), h + 160)
    cx = x + min(220, wheel_area_w // 2)
    cy = y + h // 2 + 8
    outer_r = max(55, min(cx - x - 34, h // 2 - 40))
    inner_r = int(outer_r * 0.42)

    FONTS.draw_text(
        canvas, "12-NOTE CHROMATIC COLOR WHEEL", (x + 22, y + 16), role="sans_bold", size=16,
        color_bgr=THEME.ink_black, anchor="tl",
    )

    for pc, sw in enumerate(NOTE_COLOR_WHEEL):
        # C at top (-90 deg), stepping 30 deg clockwise per semitone
        a0 = -90.0 - 15.0 + pc * 30.0
        a1 = a0 + 30.0
        pts_outer = []
        pts_inner = []
        for deg in np.linspace(a0, a1, 14):
            rad = np.deg2rad(deg)
            pts_outer.append((int(round(cx + outer_r * np.cos(rad))), int(round(cy + outer_r * np.sin(rad)))))
        for deg in np.linspace(a1, a0, 14):
            rad = np.deg2rad(deg)
            pts_inner.append((int(round(cx + inner_r * np.cos(rad))), int(round(cy + inner_r * np.sin(rad)))))
        poly = np.array(pts_outer + pts_inner, dtype=np.int32)
        cv2.fillPoly(canvas, [poly], sw.fill_bgr, cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, THEME.ink_black, 2, cv2.LINE_AA)

        mid_rad = np.deg2rad((a0 + a1) * 0.5)
        tx = cx + ((outer_r + inner_r) * 0.5) * np.cos(mid_rad)
        ty = cy + ((outer_r + inner_r) * 0.5) * np.sin(mid_rad)
        FONTS.draw_text(
            canvas, sw.name, (tx, ty), role="sans_bold", size=max(14, int(outer_r * 0.16)),
            color_bgr=THEME.ink_black, anchor="mc",
        )

    FONTS.draw_text(canvas, "C = 0°", (cx, cy - 8), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "30°/semi", (cx, cy + 12), role="sans", size=12, color_bgr=THEME.ink_muted, anchor="mc")

    # Right section: Swatch Strip + 6-String Legend + Technique Legend
    rx = cx + outer_r + 36
    rw = max(200, (x + w - 22) - rx)
    cur_y = y + 18

    FONTS.draw_text(
        canvas, "EQUIDISTANT NOTE COLORS (BLACK INK ON LUMINOUS WHEEL)", (rx, cur_y), role="sans_bold", size=15,
        color_bgr=THEME.ink_black, anchor="tl",
    )
    cur_y += 32

    chip_w = max(56, (rw - 11 * 6) // 12)
    for pc, sw in enumerate(NOTE_COLOR_WHEEL):
        px = rx + pc * (chip_w + 6) + chip_w / 2.0
        draw_pill_badge(
            canvas, (px, cur_y + 18), sw.name, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=16, pad_x=8, pad_y=7, min_width=chip_w,
            radius=8,
        )
    cur_y += 58

    if show_strings:
        FONTS.draw_text(
            canvas, "COLOR-CODED GUITAR STRINGS (1 = HIGH e  →  6 = LOW E)", (rx, cur_y), role="sans_bold",
            size=15, color_bgr=THEME.ink_black, anchor="tl",
        )
        cur_y += 30
        s_chip_w = max(92, (rw - 5 * 10) // 6)
        string_descs = ["1 e  (.010)", "2 B  (.013)", "3 G  (.017)", "4 D  (.026)", "5 A  (.036)", "6 E  (.046)"]
        for idx, sw in enumerate(STRING_COLORS):
            px = rx + idx * (s_chip_w + 10) + s_chip_w / 2.0
            draw_pill_badge(
                canvas, (px, cur_y + 18), string_descs[idx], fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=8, pad_y=7, min_width=s_chip_w,
                radius=8,
            )
        cur_y += 56

    if show_techniques:
        tech_text = "ARTICULATIONS:   H = Hammer-On   |   P = Pull-Off   |   ^ full = Bend   |   / \\ = Slide   |   ~~~ = Vibrato   |   P.M. = Palm Mute   |   <12> = Harmonic"
        FONTS.draw_text(canvas, tech_text, (rx, cur_y + 6), role="sans_semi", size=14, color_bgr=THEME.ink_dark, anchor="tl",)


def draw_legend_strip(canvas: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    """Compact horizontal footer legend showing all 12 notes + all 6 strings."""
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1,)
    cy = y + h // 2
    cx = x + 16
    FONTS.draw_text(canvas, "NOTES:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 72
    for sw in NOTE_COLOR_WHEEL:
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 22, cy), sw.name, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=8, pad_y=4, min_width=40, radius=7,
        )
        cx += bw + 6

    cx += 18
    cv2.line(canvas, (cx, y + 8), (cx, y + h - 8), THEME.border_medium, 2)
    cx += 18
    FONTS.draw_text(canvas, "STRINGS:", (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="ml")
    cx += 84
    for idx, sw in enumerate(STRING_COLORS):
        label = TUNING_LABELS_STD[idx]
        _, _, bw, _ = draw_pill_badge(
            canvas, (cx + 28, cy), label, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="sans_bold", font_size=14, pad_x=9, pad_y=4, min_width=52, radius=7,
        )
        cx += bw + 8


def draw_chord_diagram_card(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    voicing: ChordVoicing,
    tuning: List[int] = STANDARD_TUNING,
    active: bool = False,
    show_notes: bool = True,
    show_fingers: bool = True,
    show_strum: bool = True,
    compact: bool = False,
) -> None:
    """
    Draw a daylight-theme guitar chord diagram card with color-coded strings,
    color-wheel note dots with crisp black note names, finger numbers, and strum arrows.
    """
    x, y, w, h = rect
    border_col = THEME.playhead_bgr if active else THEME.border_light
    border_th = 4 if active else 2
    fill_col = (255, 250, 240) if active else THEME.card_bg
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=fill_col, border_bgr=border_col, thickness=border_th)

    # Title + Interval badge
    title_sz = 20 if compact else 24
    FONTS.draw_text(
        canvas, voicing.name, (x + w / 2.0, y + (14 if compact else 18)), role="display", size=title_sz,
        color_bgr=THEME.ink_black, anchor="tc",
    )
    if voicing.intervals and not compact:
        FONTS.draw_text(
            canvas, voicing.intervals, (x + w / 2.0, y + 48), role="sans_semi", size=14,
            color_bgr=THEME.ink_muted, anchor="tc",
        )

    # Diagram grid bounds
    num_frets = 5
    grid_top = y + (68 if compact else 108)
    grid_bottom = y + h - (58 if (show_strum and voicing.strum_pattern and not compact) else 32)
    grid_h = max(90, grid_bottom - grid_top)
    grid_w = min(w - 64, int(grid_h * 0.96))
    gx0 = int(round(x + (w - grid_w) / 2.0 + 6))
    gx1 = gx0 + grid_w
    str_dx = grid_w / 5.0
    fret_dy = grid_h / float(num_frets)

    # Fret position label (e.g., "6fr") if base_fret > 1
    if voicing.base_fret > 1:
        FONTS.draw_text(
            canvas, f"{voicing.base_fret}fr", (gx0 - 12, grid_top + fret_dy * 0.5), role="mono_bold",
            size=15 if compact else 17, color_bgr=THEME.ink_black, anchor="mr",
        )

    # Fret horizontal lines
    for f_i in range(num_frets + 1):
        fy = int(round(grid_top + f_i * fret_dy))
        if f_i == 0 and voicing.base_fret == 1:
            cv2.line(canvas, (gx0 - 2, fy), (gx1 + 2, fy), THEME.ink_black, 6, cv2.LINE_AA)
        else:
            cv2.line(canvas, (gx0, fy), (gx1, fy), THEME.border_medium, 2, cv2.LINE_AA)

    # 6 vertical string lines (left = string 6 low E, right = string 1 high e)
    for idx_low in range(6):
        s_idx = 5 - idx_low
        sw = get_string_swatch(s_idx)
        sx = int(round(gx0 + idx_low * str_dx))
        # Taper thickness: low E (idx_low=0) thickest -> high e (idx_low=5) thinnest
        thick = max(1, int(round(3.5 - idx_low * 0.4)))
        cv2.line(canvas, (sx, grid_top), (sx, grid_top + int(round(grid_h))), sw.border_bgr, thick, cv2.LINE_AA)

    # Barre bar (if present)
    if voicing.barre is not None:
        b_fret, i_from, i_to = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= num_frets:
            by = int(round(grid_top + (rel_f - 0.5) * fret_dy))
            bx0 = int(round(gx0 + i_from * str_dx))
            bx1 = int(round(gx0 + i_to * str_dx))
            cv2.line(canvas, (bx0, by), (bx1, by), (210, 215, 224), 16, cv2.LINE_AA)
            cv2.line(canvas, (bx0, by), (bx1, by), THEME.ink_dark, 2, cv2.LINE_AA)

    # Note markers (X, O, and fretted color-wheel dots with black text)
    dot_r = max(10, min(16, int(min(str_dx, fret_dy) * 0.37)))
    for idx_low in range(6):
        s_idx = 5 - idx_low
        fret = voicing.frets_6_to_1[idx_low]
        finger = voicing.fingers_6_to_1[idx_low]
        sx = gx0 + idx_low * str_dx
        top_sym_y = grid_top - (16 if compact else 20)

        if fret is None:
            FONTS.draw_text(canvas, "X", (sx, top_sym_y), role="sans_bold", size=16 if compact else 18, color_bgr=THEME.ink_muted, anchor="mc")
            continue

        midi = fret_to_midi(s_idx, fret, tuning)
        note_sw = get_note_swatch(midi)
        note_name = midi_to_note_name(midi)

        if fret == 0:
            # Open string colored ring + note name
            ring_r = max(8, dot_r - 3)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(sx)), int(round(top_sym_y))), ring_r, THEME.ink_black, 2, cv2.LINE_AA)
            FONTS.draw_text(
                canvas, note_name if show_notes else "O", (sx, top_sym_y), role="sans_bold",
                size=11 if compact else 13, color_bgr=THEME.ink_black, anchor="mc",
            )
        else:
            rel_f = fret - voicing.base_fret + 1
            if 1 <= rel_f <= num_frets:
                dy = grid_top + (rel_f - 0.5) * fret_dy
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, note_sw.fill_bgr, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(round(sx)), int(round(dy))), dot_r, THEME.ink_black, 2, cv2.LINE_AA)
                label = note_name if show_notes else (str(finger) if finger > 0 else "")
                FONTS.draw_text(
                    canvas, label, (sx, dy), role="sans_bold", size=12 if compact else 14,
                    color_bgr=THEME.ink_black, anchor="mc",
                )
                if show_fingers and finger > 0 and not compact:
                    FONTS.draw_text(
                        canvas, str(finger), (sx + dot_r + 6, dy + dot_r - 1), role="mono_bold", size=13,
                        color_bgr=THEME.ink_black, anchor="mc",
                    )

    # Bottom string names + optional strumming pattern
    str_names = ["E", "A", "D", "G", "B", "e"]
    for idx_low, sn in enumerate(str_names):
        sx = gx0 + idx_low * str_dx
        FONTS.draw_text(canvas, sn, (sx, grid_top + grid_h + 8), role="mono_bold", size=13, color_bgr=THEME.ink_muted, anchor="tc")

    if show_strum and voicing.strum_pattern and not compact:
        pretty_strum = voicing.strum_pattern.replace("D", "↓").replace("U", "↑")
        FONTS.draw_text(
            canvas, f"Strum:  {pretty_strum}", (x + w / 2.0, y + h - 12), role="sans_bold", size=14,
            color_bgr=THEME.ink_black, anchor="bc",
        )


def draw_chord_progression_strip(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    chord_slots: Sequence[Tuple[float, float, str]],
    playhead_beat: Optional[float] = None,
    tuning: List[int] = STANDARD_TUNING,
) -> None:
    """Render a horizontal strip of compact chord diagram cards synced to playhead_beat."""
    x, y, w, h = rect
    n = max(1, len(chord_slots))
    gap = 16
    card_w = (w - gap * (n - 1)) // n
    for i, slot in enumerate(chord_slots):
        cx = x + i * (card_w + gap)
        if len(slot) == 3:
            ranges = [(slot[0], slot[1])]
            key = slot[2]
        else:
            ranges, key = slot
        voicing = CHORD_LIBRARY.get(key)
        if voicing is None:
            continue
        is_active = (playhead_beat is not None) and any(
            b0 - 1e-4 <= playhead_beat < b1 - 1e-4 for (b0, b1) in ranges
        )
        draw_chord_diagram_card(
            canvas, (cx, y, card_w, h), voicing, tuning=tuning, active=is_active, show_notes=True,
            show_fingers=False, show_strum=False, compact=True,
        )


def draw_synced_sheet_and_tab(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    phrase: GuitarPhrase,
    beat_start: float = 0.0,
    beat_end: Optional[float] = None,
    playhead_beat: Optional[float] = None,
    show_note_names_on_sheet: bool = True,
) -> None:
    """
    Draw the synchronized Standard Sheet Music + 6-String TAB play-through panel
    with aligned rhythmic beaming, guitar articulations, pitch color wheel,
    string color coding, and unified vertical playhead bar.
    """
    x, y, w, h = rect
    if beat_end is None:
        beat_end = phrase.total_beats
    total_beats = max(1.0, beat_end - beat_start)

    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.bg_white, border_bgr=THEME.border_light, thickness=2,)

    # Horizontal geometry
    header_w = 185
    lead_in_px = 36
    tail_pad_px = 34
    x_clef_area = x + 16
    x_bar_start = x + header_w
    x_music_start = x_bar_start + lead_in_px
    x_music_end = x + w - 26 - tail_pad_px
    usable_w = max(200.0, x_music_end - x_music_start)
    x_end_bar = x + w - 24

    def beat_to_x(b: float) -> float:
        return x_music_start + ((b - beat_start) / total_beats) * usable_w

    # Vertical geometry with clean dedicated Chord Lane above Sheet Music & generous bottom cue space
    ruler_h = 34
    sheet_top_pad = 104
    staff_sp = 19.0
    # 5 staff lines: top line F5 = y_f5, bottom line E4 = y_e4
    y_f5 = y + ruler_h + sheet_top_pad
    y_e4 = y_f5 + 4.0 * staff_sp

    # TAB staff below sheet music
    tab_sp = 29.0
    y_tab_top = y_e4 + 106
    y_tab_bottom = y_tab_top + 5.0 * tab_sp

    def step_to_y(step: int) -> float:
        # step 2 = E4 (y_e4), step 10 = F5 (y_f5)
        return y_e4 - (step - 2) * (staff_sp * 0.5)

    def string_to_y(s_idx: int) -> float:
        return y_tab_top + s_idx * tab_sp

    # 1. Draw translucent playhead highlight band behind staff/tab BEFORE drawing notes
    px_play = None
    if playhead_beat is not None and (beat_start - 1e-4 <= playhead_beat <= beat_end + 1e-4):
        px_play = beat_to_x(playhead_beat)
        band_w = 42
        band_top = y + ruler_h + 42
        band_bot = int(round(y_tab_bottom + 42))
        draw_rounded_rect(
            canvas, (int(round(px_play - band_w / 2.0)), band_top, band_w, band_bot - band_top), 8,
            fill_bgr=THEME.playhead_band_bgr, border_bgr=None, alpha=0.58,
        )

    # 2. Top beat & measure ruler + vertical beat grid + measure barlines
    bpb = phrase.beats_per_bar
    b = math.floor(beat_start)
    while b <= beat_end + 1e-4:
        bx = int(round(beat_to_x(b)))
        is_bar = abs((b % bpb)) < 1e-4 or abs((b % bpb) - bpb) < 1e-4
        if is_bar:
            bar_idx = int(round(b / bpb)) + 1
            if b < beat_end - 1e-4:
                FONTS.draw_text(
                    canvas, f"M{bar_idx}", (bx, y + 18), role="sans_bold", size=15, color_bgr=THEME.ink_black,
                    anchor="mc",
                )
            # Measure barline through BOTH sheet staff and TAB
            if b > beat_start + 1e-4 and b < beat_end - 1e-4:
                cv2.line(canvas, (bx, int(round(y_f5))), (bx, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
                cv2.line(canvas, (bx, int(round(y_tab_top))), (bx, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
        else:
            beat_num = int(round(b % bpb)) + 1
            FONTS.draw_text(canvas, str(beat_num), (bx, y + 18), role="mono", size=13, color_bgr=THEME.ink_faint, anchor="mc",)
            cv2.line(canvas, (bx, int(round(y_f5 - 12))), (bx, int(round(y_tab_bottom + 14))), THEME.beat_grid, 1, cv2.LINE_AA)
        b += 1.0

    # 3. Sheet Music 5 horizontal staff lines
    for i in range(5):
        sy = int(round(y_f5 + i * staff_sp))
        cv2.line(canvas, (x_clef_area, sy), (x_end_bar, sy), THEME.staff_line, 2, cv2.LINE_AA)

    # Opening system barline + thick left bracket connecting Sheet Music & TAB
    cv2.line(canvas, (x_clef_area, int(round(y_f5))), (x_clef_area, int(round(y_tab_bottom))), THEME.bar_line, 3, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_f5))), (x_bar_start, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_bar_start, int(round(y_tab_top))), (x_bar_start, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    # Ending double barline
    cv2.line(canvas, (x_end_bar - 6, int(round(y_f5))), (x_end_bar - 6, int(round(y_e4))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_f5))), (x_end_bar, int(round(y_e4))), THEME.bar_line, 4, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar - 6, int(round(y_tab_top))), (x_end_bar - 6, int(round(y_tab_bottom))), THEME.bar_line, 2, cv2.LINE_AA)
    cv2.line(canvas, (x_end_bar, int(round(y_tab_top))), (x_end_bar, int(round(y_tab_bottom))), THEME.bar_line, 4, cv2.LINE_AA)

    # Treble clef + Key signature + Time signature
    draw_treble_clef(canvas, x_clef_area + 34, y_e4, staff_sp, color_bgr=THEME.ink_black, show_8vb=True)

    ks_count = KEY_SIGNATURES.get(phrase.key_sig, 0)
    ks_x = x_clef_area + 70
    if ks_count > 0:
        for k_i in range(ks_count):
            draw_accidental(canvas, "#", ks_x + k_i * 12, step_to_y(TREBLE_SHARP_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += ks_count * 12 + 8
    elif ks_count < 0:
        for k_i in range(-ks_count):
            draw_accidental(canvas, "b", ks_x + k_i * 12, step_to_y(TREBLE_FLAT_STEPS[k_i]), staff_sp, THEME.ink_black)
        ks_x += (-ks_count) * 12 + 8

    # Time signature digits (centered on upper/lower half of staff)
    ts_x = max(ks_x + 12, x_bar_start - 34)
    FONTS.draw_text(canvas, str(phrase.time_sig[0]), (ts_x, y_f5 + staff_sp * 1.0), role="serif", size=30, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, str(phrase.time_sig[1]), (ts_x, y_f5 + staff_sp * 3.0), role="serif", size=30, color_bgr=THEME.ink_black, anchor="mc")

    # 4. TAB 6 color-coded string lines + left string badges
    FONTS.draw_text(canvas, "T", (x_clef_area + 24, y_tab_top + 1.1 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "A", (x_clef_area + 24, y_tab_top + 2.5 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")
    FONTS.draw_text(canvas, "B", (x_clef_area + 24, y_tab_top + 3.9 * tab_sp), role="display", size=24, color_bgr=THEME.ink_black, anchor="mc")

    for s_idx in range(6):
        sy = int(round(string_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        # String rail in tinted dark string color; thickness increases toward low E
        rail_thick = max(2, int(round(1.6 + s_idx * 0.38)))
        cv2.line(canvas, (x_clef_area + 54, sy), (x_end_bar, sy), sw.border_bgr, rail_thick, cv2.LINE_AA)
        # String badge on left header
        s_label = midi_to_note_name(phrase.tuning[s_idx])
        if s_idx == 0 and s_label == "E":
            s_label = "e"
        draw_pill_badge(
            canvas, (x_bar_start - 36, sy), f"{s_idx + 1} {s_label}", fill_bgr=sw.fill_bgr,
            border_bgr=sw.border_bgr, text_bgr=THEME.ink_black, role="mono_bold", font_size=14, pad_x=9,
            pad_y=4, min_width=52, radius=7,
        )

    # 5. Filter & group visible events by start_beat
    vis_events = [
        ev for ev in phrase.events
        if beat_start - 1e-4 <= ev.start_beat < beat_end - 1e-4
    ]
    vis_events.sort(key=lambda e: (e.start_beat, -e.string_idx))

    groups: List[Tuple[float, List[GuitarNoteEvent]]] = []
    for ev in vis_events:
        if groups and abs(groups[-1][0] - ev.start_beat) < 1e-4:
            groups[-1][1].append(ev)
        else:
            groups.append((ev.start_beat, [ev]))

    prefer_flats = phrase.prefer_flats
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(phrase.key_sig, 0) < 0

    active_set = set(id(e) for e in _active_events_at_beat(phrase.events, playhead_beat))

    # Draw chord symbols above staff (only when chord_label changes or appears)
    last_chord_x = -999.0
    for b_pos, grp in groups:
        clabels = [e.chord_label for e in grp if e.chord_label]
        if clabels:
            gx = beat_to_x(b_pos)
            if gx - last_chord_x > 46:
                draw_pill_badge(
                    canvas, (gx, y + ruler_h + 22), clabels[0], fill_bgr=(238, 244, 255),
                    border_bgr=(110, 145, 210), text_bgr=THEME.ink_black, role="sans_bold", font_size=15,
                    pad_x=10, pad_y=4, radius=7,
                )
                last_chord_x = gx

    # Compute stem metadata for rhythmic beaming
    stem_infos = []
    for b_pos, grp in groups:
        gx = beat_to_x(b_pos)
        dur = min(e.duration_beats for e in grp)
        steps_and_accs = [
            midi_to_treble_staff_position(e.sounding_midi(phrase.tuning), phrase.key_sig, prefer_flats)
            for e in grp
        ]
        steps = [sa[0] for sa in steps_and_accs]
        avg_step = sum(steps) / len(steps)
        stem_up = avg_step < 6.0  # below B4 middle line -> stem up
        min_step, max_step = min(steps), max(steps)

        rx = 0.66 * staff_sp
        stem_len = 3.2 * staff_sp
        if dur >= 3.99:
            # Whole note has no stem
            stem_x = gx
            stem_tip_y = step_to_y(max_step)
        elif stem_up:
            stem_x = gx + rx - 1.5
            stem_tip_y = step_to_y(max_step) - stem_len
        else:
            stem_x = gx - rx + 1.5
            stem_tip_y = step_to_y(min_step) + stem_len

        stem_infos.append({
            "beat": b_pos,
            "gx": gx,
            "grp": grp,
            "dur": dur,
            "steps_accs": steps_and_accs,
            "stem_up": stem_up,
            "stem_x": stem_x,
            "stem_tip_y": stem_tip_y,
            "min_step": min_step,
            "max_step": max_step,
        })

    # Partition into rhythmic beam groups (consecutive notes with dur <= 0.55 inside same integer beat)
    beam_runs: List[List[int]] = []
    cur_run: List[int] = []
    for idx, info in enumerate(stem_infos):
        is_beamable = info["dur"] <= 0.55 and len(info["grp"]) <= 3
        if is_beamable:
            if not cur_run:
                cur_run = [idx]
            else:
                prev = stem_infos[cur_run[-1]]
                same_beat = int(prev["beat"] // 1.0) == int(info["beat"] // 1.0)
                close_in_time = (info["beat"] - prev["beat"]) <= 0.55
                if same_beat and close_in_time:
                    cur_run.append(idx)
                else:
                    if len(cur_run) >= 2:
                        beam_runs.append(cur_run)
                    cur_run = [idx]
        else:
            if len(cur_run) >= 2:
                beam_runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= 2:
        beam_runs.append(cur_run)

    beamed_indices = set(i for run in beam_runs for i in run)

    # Align beam directions & compute sloped/flat beam line on Sheet Music + TAB rhythm
    for run in beam_runs:
        avg_dir = sum(1 if stem_infos[i]["stem_up"] else -1 for i in run)
        unified_up = avg_dir >= 0
        for i in run:
            inf = stem_infos[i]
            inf["stem_up"] = unified_up
            rx = 0.66 * staff_sp
            if unified_up:
                inf["stem_x"] = inf["gx"] + rx - 1.5
                inf["stem_tip_y"] = step_to_y(inf["max_step"]) - 3.1 * staff_sp
            else:
                inf["stem_x"] = inf["gx"] - rx + 1.5
                inf["stem_tip_y"] = step_to_y(inf["min_step"]) + 3.1 * staff_sp

        # Level or gently sloped beam clearance
        if unified_up:
            target_y = min(stem_infos[i]["stem_tip_y"] for i in run)
            for i in run:
                stem_infos[i]["stem_tip_y"] = target_y
        else:
            target_y = max(stem_infos[i]["stem_tip_y"] for i in run)
            for i in run:
                stem_infos[i]["stem_tip_y"] = target_y

        # Draw Sheet Music Beam(s)
        x0 = stem_infos[run[0]]["stem_x"]
        x1 = stem_infos[run[-1]]["stem_x"]
        y_b = stem_infos[run[0]]["stem_tip_y"]
        cv2.line(canvas, (int(round(x0)), int(round(y_b))), (int(round(x1)), int(round(y_b))), THEME.ink_black, 6, cv2.LINE_AA)
        # Secondary 16th beam where dur <= 0.30
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            y_b2 = y_b + (9 if unified_up else -9)
            for k in range(len(run) - 1):
                if stem_infos[run[k]]["dur"] <= 0.30 or stem_infos[run[k + 1]]["dur"] <= 0.30:
                    sx0 = stem_infos[run[k]]["stem_x"]
                    sx1 = stem_infos[run[k + 1]]["stem_x"]
                    cv2.line(canvas, (int(round(sx0)), int(round(y_b2))), (int(round(sx1)), int(round(y_b2))), THEME.ink_black, 5, cv2.LINE_AA)

        # Draw TAB Rhythm Beam below TAB
        tx0 = stem_infos[run[0]]["gx"]
        tx1 = stem_infos[run[-1]]["gx"]
        y_tab_rhythm = y_tab_bottom + 34
        cv2.line(canvas, (int(round(tx0)), int(round(y_tab_rhythm))), (int(round(tx1)), int(round(y_tab_rhythm))), THEME.ink_black, 5, cv2.LINE_AA)
        if any(stem_infos[i]["dur"] <= 0.30 for i in run):
            cv2.line(canvas, (int(round(tx0)), int(round(y_tab_rhythm - 7))), (int(round(tx1)), int(round(y_tab_rhythm - 7))), THEME.ink_black, 4, cv2.LINE_AA)

    # 5b. Draw synchronized vertical playhead line behind note pills (keeps fret numbers/note names crystal-clear)
    if px_play is not None:
        ix = int(round(px_play))
        top_cursor_y = y + ruler_h + 42
        bot_cursor_y = int(round(y_tab_bottom + 42))
        cv2.line(canvas, (ix, top_cursor_y), (ix, bot_cursor_y), THEME.playhead_bgr, 3, cv2.LINE_AA)
        tri_top = np.array([[ix, top_cursor_y + 10], [ix - 9, top_cursor_y - 4], [ix + 9, top_cursor_y - 4]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri_top], THEME.playhead_bgr, cv2.LINE_AA)
        tri_bot = np.array([[ix, bot_cursor_y - 10], [ix - 9, bot_cursor_y + 4], [ix + 9, bot_cursor_y + 4]], dtype=np.int32)
        cv2.fillPoly(canvas, [tri_bot], THEME.playhead_bgr, cv2.LINE_AA)

    # 6. Draw all Sheet Music notes, ledger lines, stems, flags + TAB fret pills & rhythm stems
    prev_note_xy_by_string: Dict[int, Tuple[float, float, GuitarNoteEvent]] = {}
    for idx, inf in enumerate(stem_infos):
        gx = inf["gx"]
        grp = inf["grp"]
        dur = inf["dur"]
        stem_up = inf["stem_up"]
        stem_x = inf["stem_x"]
        stem_tip_y = inf["stem_tip_y"]

        # Sheet Music ledger lines
        min_s = inf["min_step"]
        max_s = inf["max_step"]
        led_half = 0.96 * staff_sp
        if min_s <= 0:
            s_cur = 0
            while s_cur >= min_s:
                if s_cur % 2 == 0:
                    ly = int(round(step_to_y(s_cur)))
                    cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                s_cur -= 2
        if max_s >= 12:
            s_cur = 12
            while s_cur <= max_s:
                ly = int(round(step_to_y(s_cur)))
                cv2.line(canvas, (int(round(gx - led_half)), ly), (int(round(gx + led_half)), ly), THEME.staff_line, 2, cv2.LINE_AA)
                s_cur += 2

        # Stem on Sheet Music
        if dur < 3.99:
            base_step = inf["min_step"] if stem_up else inf["max_step"]
            base_y = step_to_y(base_step)
            cv2.line(
                canvas, (int(round(stem_x)), int(round(base_y))), (int(round(stem_x)), int(round(stem_tip_y))),
                THEME.ink_black, 2, cv2.LINE_AA,
            )
            if idx not in beamed_indices and dur <= 0.55:
                n_flags = 2 if dur <= 0.30 else 1
                draw_eighth_flag(canvas, stem_x, stem_tip_y, stem_up, n_flags, staff_sp, THEME.ink_black)

        # TAB rhythm stem below bottom string
        y_tab_r_top = y_tab_bottom + 14
        y_tab_r_bot = y_tab_bottom + 34
        if dur < 3.99:
            if dur >= 1.99:
                # Half note stem starts slightly lower on TAB
                y_tab_r_top = y_tab_bottom + 20
            cv2.line(canvas, (int(round(gx)), int(round(y_tab_r_top))), (int(round(gx)), int(round(y_tab_r_bot))), THEME.ink_dark, 2, cv2.LINE_AA)
            if idx not in beamed_indices and dur <= 0.55:
                n_flags = 2 if dur <= 0.30 else 1
                draw_eighth_flag(canvas, gx, y_tab_r_bot, False, n_flags, 10.0, THEME.ink_dark)

        # Draw each notehead on Sheet Music + fret pill on TAB
        sorted_pairs = sorted(zip(grp, inf["steps_accs"]), key=lambda p: p[1][0])
        prev_step = None
        acc_offset_count = 0
        for ev, (step, shown_acc) in sorted_pairs:
            midi = ev.sounding_midi(phrase.tuning)
            sw = get_note_swatch(midi)
            is_act = id(ev) in active_set
            note_name = midi_to_note_name(midi, prefer_flats=prefer_flats)

            # Offset adjacent seconds on Sheet Music
            nx = gx
            if prev_step is not None and abs(step - prev_step) == 1:
                nx = gx + 1.25 * 0.66 * staff_sp * (1 if stem_up else -1)
            prev_step = step
            ny = step_to_y(step)

            if shown_acc:
                ax = gx - 1.35 * staff_sp - acc_offset_count * 12
                draw_accidental(canvas, shown_acc, ax, ny, staff_sp, THEME.ink_black)
                acc_offset_count += 1

            draw_notehead(
                canvas, nx, ny, staff_sp, fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
                duration_beats=ev.duration_beats, is_harmonic=(ev.technique == "harmonic"),
                is_muted=(ev.fret < 0), active=is_act,
                note_label=(note_name if show_note_names_on_sheet else ""),
            )

            # Dotted rhythm dot on sheet music
            if abs(ev.duration_beats - 1.5) < 0.05 or abs(ev.duration_beats - 0.75) < 0.05 or abs(ev.duration_beats - 3.0) < 0.05:
                dot_y = ny - (0.3 * staff_sp if step % 2 == 0 else 0.0)
                cv2.circle(canvas, (int(round(nx + 0.98 * staff_sp)), int(round(dot_y))), 4, THEME.ink_black, -1, cv2.LINE_AA)

            # TAB fret pill on corresponding string
            ty = string_to_y(ev.string_idx)
            fret_str = "X" if ev.fret < 0 else str(ev.fret)
            if ev.technique == "harmonic":
                fret_str = f"<{fret_str}>"

            if is_act:
                draw_rounded_rect(
                    canvas, (int(round(gx - 22)), int(round(ty - 17)), 44, 34), 10, fill_bgr=None,
                    border_bgr=THEME.playhead_bgr, thickness=3,
                )

            draw_pill_badge(
                canvas, (gx, ty), fret_str, fill_bgr=sw.fill_bgr,
                border_bgr=THEME.ink_black if is_act else sw.border_bgr, text_bgr=THEME.ink_black,
                role="mono_bold", font_size=18, pad_x=9, pad_y=4, border_thickness=3 if is_act else 2,
                min_width=32, radius=8,
            )

            # Articulations on TAB
            if ev.technique in ("bend_full", "bend_half"):
                lbl = "full" if ev.technique == "bend_full" else "1/2"
                draw_bend_arrow(canvas, gx + 4, ty, y_tab_top - 16, label=lbl, color_bgr=THEME.ink_black)
            elif ev.technique == "vibrato":
                vx1 = min(x_end_bar - 10, beat_to_x(ev.start_beat + ev.duration_beats) - 8)
                draw_vibrato_wave(canvas, gx + 20, vx1, y_tab_top - 18, amplitude=4.0, period=11.0, color_bgr=THEME.ink_black)
            elif ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                sx_end = gx + 34
                dy = -9 if ev.technique == "slide_up" else 9
                cv2.line(canvas, (int(round(gx + 18)), int(round(ty - dy * 0.4))), (int(round(sx_end)), int(round(ty + dy))), THEME.ink_black, 3, cv2.LINE_AA)
            elif ev.technique in ("hammer", "pull"):
                prev_info = prev_note_xy_by_string.get(ev.string_idx)
                if prev_info is not None:
                    px0, py0, _ = prev_info
                    lbl = "H" if ev.technique == "hammer" else "P"
                    draw_slur_arc(canvas, px0 + 8, py0 - 14, gx - 8, ty - 14, above=True, label=lbl, color_bgr=THEME.ink_black, thickness=2)
                    prev_step_s, _ = midi_to_treble_staff_position(prev_info[2].sounding_midi(phrase.tuning), phrase.key_sig, prefer_flats)
                    draw_slur_arc(canvas, px0 + 4, step_to_y(prev_step_s) - 16, nx - 4, ny - 16, above=True, label="", color_bgr=THEME.ink_dark, thickness=2)
            elif ev.technique == "palm_mute":
                FONTS.draw_text(canvas, "P.M.", (gx, y_tab_top - 18), role="sans_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")

            if ev.cue:
                FONTS.draw_text(canvas, ev.cue, (gx, y_tab_bottom + 50), role="sans_bold", size=14, color_bgr=THEME.ink_dark, anchor="tc")

            prev_note_xy_by_string[ev.string_idx] = (gx, ty, ev)


def draw_fretboard_visualizer(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    tuning: List[int] = STANDARD_TUNING,
    fret_min: int = 0,
    fret_max: int = 15,
    active_events: Optional[Sequence[GuitarNoteEvent]] = None,
    context_events: Optional[Sequence[GuitarNoteEvent]] = None,
    scale_positions: Optional[Sequence[Tuple[int, int, int]]] = None,
    scale_degree_map: Optional[Dict[int, str]] = None,
    title: str = "GUITAR FRETBOARD POSITION MAP",
    show_note_names: bool = True,
    prefer_flats: bool = False,
) -> None:
    """
    Draw a bright, crystal-clear horizontal guitar fretboard synced with the active playhead.
    Displays:
      - Open string color pills on the left
      - Fretboard maple neck, nut, fret wires, inlay dots (3, 5, 7, 9, 12 double, 15...)
      - Context dots (scale box or solo lick trail)
      - Large glowing active note circles with bold BLACK note names & fret/finger callouts
    """
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 14, fill_bgr=THEME.card_bg, border_bgr=THEME.border_light, thickness=2,)

    FONTS.draw_text(canvas, title, (x + 22, y + 14), role="sans_bold", size=16, color_bgr=THEME.ink_black, anchor="tl")
    if active_events:
        act_parts = []
        for ev in active_events[:3]:
            if ev.fret >= 0:
                m_a = ev.sounding_midi(tuning)
                n_a = midi_to_note_name(m_a, prefer_flats=prefer_flats, with_octave=True)
                f_part = f"Fret {ev.fret}" + (f" (Finger {ev.finger})" if ev.finger else "")
                act_parts.append(f"{n_a}: Str {ev.string_idx + 1}, {f_part}")
        if act_parts:
            hdr_badge = "ACTIVE  •  " + "   |   ".join(act_parts)
            tw_h, _ = FONTS.measure_text(hdr_badge, role="mono_bold", size=14)
            draw_pill_badge(
                canvas, (x + w - 24 - (tw_h + 24) / 2.0, y + 23), hdr_badge,
                fill_bgr=THEME.playhead_badge_fill, border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black,
                role="mono_bold", font_size=14, pad_x=12, pad_y=5, border_thickness=2, radius=8,
            )

    # Neck bounding box
    neck_x0 = x + 115
    neck_x1 = x + w - 28
    neck_y0 = y + 54
    neck_y1 = y + h - 42
    neck_w = max(200, neck_x1 - neck_x0)
    neck_h = max(120, neck_y1 - neck_y0)

    # Semi-logarithmic fret X positions so lower frets are wider yet upper frets remain spacious
    # Fret 0 (nut column) gets a compact dedicated width
    nut_w = 46 if fret_min == 0 else 0
    fret_weights = [1.0 / (1.0 + 0.035 * (f - 1)) for f in range(max(1, fret_min), fret_max + 1)]
    tot_w = sum(fret_weights)
    avail_w = neck_w - nut_w

    # Compute x boundaries for each fret cell
    fret_left_x: Dict[int, float] = {}
    fret_right_x: Dict[int, float] = {}
    cur_fx = float(neck_x0)
    if fret_min == 0:
        fret_left_x[0] = cur_fx
        cur_fx += nut_w
        fret_right_x[0] = cur_fx
    for idx_f, f in enumerate(range(max(1, fret_min), fret_max + 1)):
        fw = (fret_weights[idx_f] / tot_w) * avail_w
        fret_left_x[f] = cur_fx
        cur_fx += fw
        fret_right_x[f] = cur_fx

    def fret_center_x(f: int) -> float:
        f_clamped = max(fret_min, min(fret_max, f))
        return 0.5 * (fret_left_x[f_clamped] + fret_right_x[f_clamped])

    # Maple wood background for fretted area
    fretted_x0 = int(round(neck_x0 + nut_w))
    draw_rounded_rect(
        canvas, (fretted_x0, neck_y0, neck_x1 - fretted_x0, neck_h), 8, fill_bgr=THEME.fretboard_wood,
        border_bgr=THEME.fretboard_border, thickness=2,
    )

    # Subtle alternating fret shading for even easier visual counting
    for f in range(max(1, fret_min), fret_max + 1):
        if f in (3, 5, 7, 9, 12, 15, 17, 19, 21):
            fx0 = int(round(fret_left_x[f])) + 2
            fx1 = int(round(fret_right_x[f])) - 2
            cv2.rectangle(canvas, (fx0, neck_y0 + 2), (fx1, neck_y1 - 2), THEME.fretboard_wood_alt, -1)

    # Inlay dots (3, 5, 7, 9, 12 double, 15, 17, 19, 21)
    mid_y = (neck_y0 + neck_y1) / 2.0
    inlay_r = max(7, min(11, int(neck_h * 0.045)))
    for f in range(max(1, fret_min), fret_max + 1):
        cx_f = int(round(fret_center_x(f)))
        if f in (3, 5, 7, 9, 15, 17, 19, 21):
            cv2.circle(canvas, (cx_f, int(round(mid_y))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
        elif f == 12:
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.28))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_f, int(round(neck_y0 + neck_h * 0.72))), inlay_r, THEME.fretboard_inlay, -1, cv2.LINE_AA)

    # Fret wires + Nut + Fret numbers along bottom
    if fret_min == 0:
        cv2.rectangle(canvas, (int(round(fret_right_x[0] - 4)), neck_y0 - 2), (int(round(fret_right_x[0] + 4)), neck_y1 + 2), THEME.fretboard_nut, -1)
        FONTS.draw_text(canvas, "0", (fret_center_x(0), neck_y1 + 18), role="mono_bold", size=16, color_bgr=THEME.ink_black, anchor="mc")

    for f in range(max(1, fret_min), fret_max + 1):
        wx = int(round(fret_right_x[f]))
        cv2.line(canvas, (wx, neck_y0), (wx, neck_y1), THEME.fretboard_wire, 3, cv2.LINE_AA)
        is_marker = f in (3, 5, 7, 9, 12, 15, 17, 19, 21)
        FONTS.draw_text(
            canvas, str(f), (fret_center_x(f), neck_y1 + 18), role="mono_bold" if is_marker else "mono",
            size=16 if is_marker else 14, color_bgr=THEME.ink_black if is_marker else THEME.ink_muted,
            anchor="mc",
        )

    # 6 strings (0 = high e top, 5 = low E bottom)
    pad_str = max(18, int(neck_h * 0.095))
    str_span = neck_h - 2 * pad_str

    def s_to_y(s_idx: int) -> float:
        return neck_y0 + pad_str + (s_idx / 5.0) * str_span

    for s_idx in range(6):
        sy = int(round(s_to_y(s_idx)))
        sw = get_string_swatch(s_idx)
        thick = max(2, int(round(1.6 + s_idx * 0.55)))
        cv2.line(canvas, (neck_x0, sy), (neck_x1, sy), sw.border_bgr, thick, cv2.LINE_AA)
        # Left string label badge
        s_note = midi_to_note_name(tuning[s_idx], prefer_flats=prefer_flats)
        if s_idx == 0 and s_note == "E":
            s_note = "e"
        draw_pill_badge(
            canvas, (x + 56, sy), f"{s_idx + 1} {s_note}", fill_bgr=sw.fill_bgr, border_bgr=sw.border_bgr,
            text_bgr=THEME.ink_black, role="mono_bold", font_size=15, pad_x=10, pad_y=4, min_width=64, radius=8,
        )

    # Layer 1: Scale positions or Solo phrase context dots
    drawn_context = set()
    if scale_positions:
        for s_idx, f, m in scale_positions:
            if not (fret_min <= f <= fret_max):
                continue
            drawn_context.add((s_idx, f))
            cx = fret_center_x(f)
            cy = s_to_y(s_idx)
            sw = get_note_swatch(m)
            is_root = (scale_degree_map is not None and scale_degree_map.get(m % 12) == "R")
            r = 16 if is_root else 14
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, sw.fill_bgr if is_root else sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, THEME.ink_black if is_root else sw.border_bgr, 3 if is_root else 2, cv2.LINE_AA)
            lbl = midi_to_note_name(m, prefer_flats=prefer_flats)
            if scale_degree_map and not show_note_names:
                lbl = scale_degree_map.get(m % 12, lbl)
            FONTS.draw_text(canvas, lbl, (cx, cy), role="sans_bold", size=13, color_bgr=THEME.ink_black, anchor="mc")

    if context_events:
        for ev in context_events:
            if ev.fret < fret_min or ev.fret > fret_max:
                continue
            if (ev.string_idx, ev.fret) in drawn_context:
                continue
            drawn_context.add((ev.string_idx, ev.fret))
            cx = fret_center_x(ev.fret)
            cy = s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 13, sw.soft_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 13, sw.border_bgr, 2, cv2.LINE_AA)
            lbl = midi_to_note_name(m, prefer_flats=prefer_flats)
            FONTS.draw_text(canvas, lbl, (cx, cy), role="sans_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")

    # Layer 2: Active Synced Note(s) at Playhead
    if active_events:
        for ev in active_events:
            if ev.fret < 0:
                continue
            f = max(fret_min, min(fret_max, ev.fret))
            cx = fret_center_x(f)
            cy = s_to_y(ev.string_idx)
            m = ev.sounding_midi(tuning)
            sw = get_note_swatch(m)
            note_txt = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)

            # Slide or bend visual indicator on fretboard
            if ev.technique in ("slide_up", "slide_down") and ev.target_fret is not None:
                tx = fret_center_x(ev.target_fret)
                cv2.arrowedLine(
                    canvas, (int(round(cx)), int(round(cy))), (int(round(tx)), int(round(cy))),
                    THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.22
                )
            elif ev.technique in ("bend_full", "bend_half"):
                arrow_dy = -30 if ev.string_idx >= 2 else 30
                cv2.arrowedLine(
                    canvas, (int(round(cx)), int(round(cy))), (int(round(cx)), int(round(cy + arrow_dy))),
                    THEME.playhead_bgr, 4, cv2.LINE_AA, tipLength=0.35
                )

            # Expanded glowing active circle
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 24, THEME.playhead_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 19, sw.fill_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(cx)), int(round(cy))), 19, THEME.ink_black, 3, cv2.LINE_AA)
            FONTS.draw_text(canvas, note_txt, (cx, cy), role="sans_bold", size=14, color_bgr=THEME.ink_black, anchor="mc")

            # Compact finger badge tucked at upper-right shoulder of active circle (avoids string collisions)
            if ev.finger and ev.finger > 0:
                fx_b = int(round(cx + 18))
                fy_b = int(round(cy - 16))
                cv2.circle(canvas, (fx_b, fy_b), 10, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx_b, fy_b), 10, THEME.playhead_bgr, 2, cv2.LINE_AA)
                FONTS.draw_text(canvas, str(ev.finger), (fx_b, fy_b), role="mono_bold", size=12, color_bgr=THEME.ink_black, anchor="mc")


def draw_beat_timeline_scrubber(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    total_beats: float,
    beats_per_bar: float,
    playhead_beat: float,
) -> None:
    """Clean timeline progress bar showing current beat position across the full solo/riff."""
    x, y, w, h = rect
    draw_rounded_rect(canvas, (x, y, w, h), 10, fill_bgr=THEME.panel_subtle, border_bgr=THEME.border_light, thickness=1)
    pad = 24
    bar_x0 = x + pad
    bar_x1 = x + w - pad
    bar_y = y + h // 2 + 4
    bar_w = max(50, bar_x1 - bar_x0)

    cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), THEME.border_medium, 6, cv2.LINE_AA)
    frac = max(0.0, min(1.0, playhead_beat / max(1e-4, total_beats)))
    px = int(round(bar_x0 + frac * bar_w))
    cv2.line(canvas, (bar_x0, bar_y), (px, bar_y), THEME.playhead_bgr, 6, cv2.LINE_AA)

    b = 0.0
    while b <= total_beats + 1e-4:
        bx = int(round(bar_x0 + (b / max(1e-4, total_beats)) * bar_w))
        is_bar = abs(b % beats_per_bar) < 1e-4 or abs((b % beats_per_bar) - beats_per_bar) < 1e-4
        if is_bar:
            cv2.line(canvas, (bx, bar_y - 10), (bx, bar_y + 10), THEME.ink_dark, 2, cv2.LINE_AA)
            if b < total_beats - 1e-4:
                FONTS.draw_text(canvas, f"Bar {int(round(b / beats_per_bar)) + 1}", (bx + 6, bar_y - 14), role="sans_bold", size=12, color_bgr=THEME.ink_dark, anchor="bl")
        b += 1.0

    cv2.circle(canvas, (px, bar_y), 11, THEME.playhead_badge_fill, -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, bar_y), 11, THEME.playhead_bgr, 3, cv2.LINE_AA)
```

#### 6. `guitar_viz/storyboard.py`

```python
"""
storyboard.py
-------------
High-resolution PNG frame and Storyboard Grid composers (NO video/MP4 generation).
Combines HeaderBanner, ChordProgressionStrip, SyncedSheetAndTabView,
FretboardVisualizer, BeatTimelineScrubber, and ColorWheelLegend.
"""

from __future__ import annotations
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .components import (
    _active_events_at_beat, draw_beat_timeline_scrubber, draw_chord_diagram_card,
    draw_chord_progression_strip, draw_color_wheel_legend, draw_fretboard_visualizer, draw_header_banner,
    draw_legend_strip, draw_synced_sheet_and_tab,
)
from .music_theory import (
    CHORD_LIBRARY, ChordVoicing, GuitarNoteEvent, GuitarPhrase, KEY_SIGNATURES, NOTE_NAMES_FLAT,
    NOTE_NAMES_SHARP, SCALES, STANDARD_TUNING, find_fretboard_positions, midi_to_note_name,
)
from .theme_fonts import FONTS, THEME, draw_pill_badge, draw_rounded_rect


def _build_active_callout(
    phrase: GuitarPhrase,
    active_events: Sequence[GuitarNoteEvent],
) -> str:
    if not active_events:
        return "Rest / Sustain"
    prefer_flats = phrase.prefer_flats
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(phrase.key_sig, 0) < 0
    parts = []
    for ev in active_events[:3]:
        if ev.fret < 0:
            parts.append(f"Str {ev.string_idx + 1}: Muted X")
        else:
            m = ev.sounding_midi(phrase.tuning)
            n = midi_to_note_name(m, prefer_flats=prefer_flats, with_octave=True)
            s_lbl = midi_to_note_name(phrase.tuning[ev.string_idx], prefer_flats=prefer_flats)
            if ev.string_idx == 0 and s_lbl == "E":
                s_lbl = "e"
            tech = f" ({ev.technique.replace('_', ' ')})" if ev.technique else ""
            parts.append(f"{n} [Str {ev.string_idx + 1} {s_lbl}, f{ev.fret}]{tech}")
    if len(active_events) > 3:
        parts.append(f"+{len(active_events) - 3} more")
    return "  •  ".join(parts)


def render_playthrough_frame(
    phrase: GuitarPhrase,
    playhead_beat: Optional[float] = 0.0,
    beat_window: Optional[Tuple[float, float]] = None,
    chord_slots: Optional[Sequence[Tuple[float, float, str]]] = None,
    scale_root_pc: Optional[int] = None,
    scale_name: Optional[str] = None,
    fret_min: int = 0,
    fret_max: int = 15,
    width: int = 2400,
    show_note_names_on_sheet: bool = True,
) -> np.ndarray:
    """
    Render a complete, crisp white-background guitar playthrough PNG frame showing:
      - Header banner with tempo/key/time/tuning & live beat/note callout
      - Optional synced chord progression card strip
      - Synchronized Standard Sheet Music + 6-String TAB with vertical playhead bar
      - Live synced Guitar Fretboard showing active note(s) + solo/scale context
      - Beat timeline scrubber + 12-Note & 6-String color legend strip
    """
    margin = 32
    gap = 20
    has_chords = bool(chord_slots)

    header_h = 112
    chord_h = 220 if has_chords else 0
    sheet_tab_h = 544
    fretboard_h = 330
    scrubber_h = 60
    legend_h = 64

    total_h = (
        margin + header_h + (gap + chord_h if has_chords else 0)
        + gap + sheet_tab_h + gap + fretboard_h + gap + scrubber_h + gap + legend_h + margin
    )

    canvas = np.full((total_h, width, 3), THEME.bg_white, dtype=np.uint8)
    inner_w = width - 2 * margin
    cur_y = margin

    active_events = _active_events_at_beat(phrase.events, playhead_beat)
    callout = _build_active_callout(phrase, active_events)

    # 1. Header Banner
    draw_header_banner(canvas, (margin, cur_y, inner_w, header_h), phrase, playhead_beat=playhead_beat, active_callout=callout)
    cur_y += header_h + gap

    # 2. Optional Chord Progression Strip
    if has_chords and chord_slots:
        draw_chord_progression_strip(canvas, (margin, cur_y, inner_w, chord_h), chord_slots, playhead_beat=playhead_beat, tuning=phrase.tuning)
        cur_y += chord_h + gap

    # 3. Synced Sheet Music + TAB + Playhead
    b0, b1 = beat_window if beat_window is not None else (0.0, phrase.total_beats)
    draw_synced_sheet_and_tab(
        canvas, (margin, cur_y, inner_w, sheet_tab_h), phrase, beat_start=b0, beat_end=b1,
        playhead_beat=playhead_beat, show_note_names_on_sheet=show_note_names_on_sheet,
    )
    cur_y += sheet_tab_h + gap

    # 4. Synced Fretboard Visualizer
    scale_positions = None
    scale_deg_map = None
    if scale_root_pc is not None and scale_name in SCALES:
        intervals, degs = SCALES[scale_name]
        target_pcs = [(scale_root_pc + iv) % 12 for iv in intervals]
        scale_positions = find_fretboard_positions(target_pcs, phrase.tuning, fret_min, fret_max)
        scale_deg_map = {(scale_root_pc + iv) % 12: deg for iv, deg in zip(intervals, degs)}

    prefer_flats = phrase.prefer_flats
    if prefer_flats is None:
        prefer_flats = KEY_SIGNATURES.get(phrase.key_sig, 0) < 0

    fb_title = "FRETBOARD POSITION MAP  (Synced Active Notes + Phrase Trail)"
    if scale_name and scale_root_pc is not None:
        r_name = (NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP)[scale_root_pc % 12]
        fb_title = f"FRETBOARD POSITION MAP  •  {r_name} {scale_name} Context  +  Synced Active Note"

    draw_fretboard_visualizer(
        canvas, (margin, cur_y, inner_w, fretboard_h), tuning=phrase.tuning, fret_min=fret_min,
        fret_max=fret_max, active_events=active_events, context_events=phrase.events,
        scale_positions=scale_positions, scale_degree_map=scale_deg_map, title=fb_title, show_note_names=True,
        prefer_flats=prefer_flats,
    )
    cur_y += fretboard_h + gap

    # 5. Beat Timeline Scrubber
    draw_beat_timeline_scrubber(
        canvas, (margin, cur_y, inner_w, scrubber_h), total_beats=phrase.total_beats,
        beats_per_bar=phrase.beats_per_bar, playhead_beat=0.0 if playhead_beat is None else playhead_beat,
    )
    cur_y += scrubber_h + gap

    # 6. Bottom Note & String Color Legend Strip
    draw_legend_strip(canvas, (margin, cur_y, inner_w, legend_h))
    return canvas


def render_storyboard_sheet(
    phrase: GuitarPhrase,
    key_beats: Sequence[float],
    step_titles: Optional[Sequence[str]] = None,
    beat_window: Optional[Tuple[float, float]] = None,
    chord_slots: Optional[Sequence[Tuple[float, float, str]]] = None,
    scale_root_pc: Optional[int] = None,
    scale_name: Optional[str] = None,
    fret_min: int = 0,
    fret_max: int = 15,
    cols: int = 2,
    panel_width: int = 1540,
    storyboard_title: Optional[str] = None,
) -> np.ndarray:
    """
    Assemble multiple synchronized playthrough frames into a multi-panel PNG Storyboard Sheet.
    Each panel shows a step badge, beat position, synced vertical playhead across Sheet+TAB,
    and synced fretboard dot!
    """
    panels: List[np.ndarray] = []
    for idx, b in enumerate(key_beats):
        frame = render_playthrough_frame(
            phrase, playhead_beat=b, beat_window=beat_window, chord_slots=chord_slots,
            scale_root_pc=scale_root_pc, scale_name=scale_name, fret_min=fret_min, fret_max=fret_max,
            width=1920, show_note_names_on_sheet=True,
        )
        # Resize cleanly to panel_width preserving aspect ratio
        scale = panel_width / float(frame.shape[1])
        ph = int(round(frame.shape[0] * scale))
        resized = cv2.resize(frame, (panel_width, ph), interpolation=cv2.INTER_AREA)

        # Wrap panel in crisp border + STEP pill header
        step_bar_h = 54
        wrapped = np.full((ph + step_bar_h + 16, panel_width + 20, 3), THEME.bg_white, dtype=np.uint8)
        draw_rounded_rect(
            wrapped, (2, 2, wrapped.shape[1] - 4, wrapped.shape[0] - 4), 16, fill_bgr=THEME.bg_white,
            border_bgr=THEME.border_medium, thickness=3,
        )
        bpb = phrase.beats_per_bar
        bar_num = int(b // bpb) + 1
        beat_in_bar = (b % bpb) + 1.0
        step_lbl = step_titles[idx] if (step_titles and idx < len(step_titles)) else f"STEP {idx + 1:02d}  •  BAR {bar_num} BEAT {beat_in_bar:.2f}"
        tw_s, _ = FONTS.measure_text(step_lbl, role="sans_bold", size=17)
        draw_pill_badge(
            wrapped, (18 + (tw_s + 32) / 2.0, 30), step_lbl, fill_bgr=THEME.playhead_badge_fill,
            border_bgr=THEME.playhead_bgr, text_bgr=THEME.ink_black, role="sans_bold", font_size=17, pad_x=16,
            pad_y=7,
        )
        wrapped[step_bar_h + 6:step_bar_h + 6 + ph, 10:10 + panel_width] = resized
        panels.append(wrapped)

    n = len(panels)
    rows = (n + cols - 1) // cols
    pw, ph = panels[0].shape[1], panels[0].shape[0]
    margin = 36
    gap = 28
    top_banner_h = 110
    footer_h = 68

    canvas_w = margin * 2 + cols * pw + (cols - 1) * gap
    canvas_h = margin + top_banner_h + gap + rows * ph + (rows - 1) * gap + gap + footer_h + margin
    board = np.full((canvas_h, canvas_w, 3), THEME.bg_white, dtype=np.uint8)

    # Top Storyboard Header
    draw_rounded_rect(
        board, (margin, margin, canvas_w - 2 * margin, top_banner_h), 16, fill_bgr=THEME.header_tint,
        border_bgr=THEME.border_light, thickness=2,
    )
    sb_title = storyboard_title or f"STORYBOARD  —  {phrase.title}"
    FONTS.draw_text(board, sb_title, (margin + 28, margin + 22), role="display", size=38, color_bgr=THEME.ink_black, anchor="tl")
    FONTS.draw_text(
        board, f"{phrase.subtitle}   |   {phrase.tempo_bpm} BPM   |   Key: {phrase.key_sig}   |   {len(key_beats)} Synced Keyframes",
        (margin + 28, margin + 70), role="sans", size=20, color_bgr=THEME.ink_muted, anchor="tl",
    )

    for i, pnl in enumerate(panels):
        r = i // cols
        c = i % cols
        px = margin + c * (pw + gap)
        py = margin + top_banner_h + gap + r * (ph + gap)
        board[py:py + ph, px:px + pw] = pnl

    # Footer Legend
    draw_legend_strip(board, (margin, canvas_h - margin - footer_h, canvas_w - 2 * margin, footer_h))
    return board


def render_chord_library_sheet(
    chord_keys: Sequence[str],
    title: str = "GUITAR CHORD LIBRARY & VOICING REFERENCE",
    subtitle: str = "Color-coded by 12-note pitch wheel & 6 guitar strings — black text for crisp daylight readability",
    cols: int = 5,
    width: int = 2400,
) -> np.ndarray:
    """Render a multi-card Chord Library PNG Sheet + Color Wheel footer."""
    voicings = [CHORD_LIBRARY[k] for k in chord_keys if k in CHORD_LIBRARY]
    rows = max(1, (len(voicings) + cols - 1) // cols)
    margin = 36
    gap = 22
    header_h = 104
    card_h = 412
    legend_h = 260
    total_h = margin + header_h + gap + rows * card_h + (rows - 1) * gap + gap + legend_h + margin

    canvas = np.full((total_h, width, 3), THEME.bg_white, dtype=np.uint8)
    inner_w = width - 2 * margin

    draw_rounded_rect(canvas, (margin, margin, inner_w, header_h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
    FONTS.draw_text(canvas, title, (margin + 24, margin + 20), role="display", size=34, color_bgr=THEME.ink_black, anchor="tl")
    FONTS.draw_text(canvas, subtitle, (margin + 24, margin + 64), role="sans", size=18, color_bgr=THEME.ink_muted, anchor="tl")

    card_w = (inner_w - (cols - 1) * gap) // cols
    y0 = margin + header_h + gap
    for i, v in enumerate(voicings):
        r = i // cols
        c = i % cols
        cx = margin + c * (card_w + gap)
        cy = y0 + r * (card_h + gap)
        draw_chord_diagram_card(canvas, (cx, cy, card_w, card_h), v, active=False, show_notes=True, show_fingers=True, show_strum=True, compact=False)

    ly = y0 + rows * card_h + (rows - 1) * gap + gap
    draw_color_wheel_legend(canvas, (margin, ly, inner_w, legend_h), show_strings=True, show_techniques=False)
    return canvas


def render_scale_fretboard_sheet(
    root_pc: int,
    scale_name: str,
    fret_min: int = 0,
    fret_max: int = 15,
    tuning: List[int] = STANDARD_TUNING,
    prefer_flats: bool = False,
    width: int = 2400,
) -> np.ndarray:
    """
    Render a dedicated Scale & Arpeggio Fretboard Sheet showing BOTH:
      1. Full Fretboard labeled by Pitch Note Names (color wheel)
      2. Full Fretboard labeled by Scale Interval Degrees (R, b3, 4, 5, b7)
      3. Color Wheel & String Legend
    """
    intervals, degs = SCALES[scale_name]
    target_pcs = [(root_pc + iv) % 12 for iv in intervals]
    positions = find_fretboard_positions(target_pcs, tuning, fret_min, fret_max)
    deg_map = {(root_pc + iv) % 12: d for iv, d in zip(intervals, degs)}
    r_name = (NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP)[root_pc % 12]

    margin = 36
    gap = 22
    header_h = 104
    fb_h = 340
    legend_h = 260
    total_h = margin + header_h + gap + fb_h + gap + fb_h + gap + legend_h + margin

    canvas = np.full((total_h, width, 3), THEME.bg_white, dtype=np.uint8)
    inner_w = width - 2 * margin
    cur_y = margin

    draw_rounded_rect(canvas, (margin, cur_y, inner_w, header_h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
    FONTS.draw_text(canvas, f"{r_name} {scale_name.upper()}  —  FULL NECK FRETBOARD MAP", (margin + 24, cur_y + 20), role="display", size=34, color_bgr=THEME.ink_black, anchor="tl")
    formula = "  •  ".join(f"{d} ({(NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP)[(root_pc + iv) % 12]})" for iv, d in zip(intervals, degs))
    FONTS.draw_text(canvas, f"Scale Tones:  {formula}", (margin + 24, cur_y + 64), role="sans_semi", size=18, color_bgr=THEME.ink_dark, anchor="tl")
    cur_y += header_h + gap

    draw_fretboard_visualizer(
        canvas, (margin, cur_y, inner_w, fb_h), tuning=tuning, fret_min=fret_min, fret_max=fret_max,
        scale_positions=positions, scale_degree_map=deg_map,
        title=f"{r_name} {scale_name} — NOTE NAMES (Dark ring = Root {r_name})", show_note_names=True,
        prefer_flats=prefer_flats,
    )
    cur_y += fb_h + gap

    draw_fretboard_visualizer(
        canvas, (margin, cur_y, inner_w, fb_h), tuning=tuning, fret_min=fret_min, fret_max=fret_max,
        scale_positions=positions, scale_degree_map=deg_map,
        title=f"{r_name} {scale_name} — INTERVAL DEGREES (R, b3, 4, 5, ...)", show_note_names=False,
        prefer_flats=prefer_flats,
    )
    cur_y += fb_h + gap

    draw_color_wheel_legend(canvas, (margin, cur_y, inner_w, legend_h))
    return canvas


def render_color_reference_sheet(width: int = 2000) -> np.ndarray:
    """Standalone high-DPI poster explaining the 12-Note Color Wheel & 6-String Color System."""
    margin = 36
    header_h = 104
    wheel_h = 460
    total_h = margin + header_h + 24 + wheel_h + margin
    canvas = np.full((total_h, width, 3), THEME.bg_white, dtype=np.uint8)
    inner_w = width - 2 * margin

    draw_rounded_rect(canvas, (margin, margin, inner_w, header_h), 14, fill_bgr=THEME.header_tint, border_bgr=THEME.border_light, thickness=2)
    FONTS.draw_text(canvas, "GUITAR VIZ — CHROMATIC NOTE WHEEL & STRING COLOR STANDARD", (margin + 24, margin + 20), role="display", size=32, color_bgr=THEME.ink_black, anchor="tl")
    FONTS.draw_text(canvas, "Equidistant 30° hues around the wheel (C = Red, D = Orange, E = Yellow, ...) calibrated for crisp black text", (margin + 24, margin + 64), role="sans", size=18, color_bgr=THEME.ink_muted, anchor="tl")

    draw_color_wheel_legend(canvas, (margin, margin + header_h + 24, inner_w, wheel_h), show_strings=True, show_techniques=True)
    return canvas


def export_playthrough_frames(
    phrase: GuitarPhrase,
    out_dir: str,
    beats_step: float = 0.5,
    beat_window: Optional[Tuple[float, float]] = None,
    chord_slots: Optional[Sequence[Tuple[float, float, str]]] = None,
    scale_root_pc: Optional[int] = None,
    scale_name: Optional[str] = None,
    fret_min: int = 0,
    fret_max: int = 15,
    width: int = 2400,
    prefix: str = "frame",
) -> List[str]:
    """
    Export sequential synchronized PNG frames (never MP4s) at fixed beat increments.
    """
    os.makedirs(out_dir, exist_ok=True)
    b0, b1 = beat_window if beat_window is not None else (0.0, phrase.total_beats)
    saved_paths: List[str] = []
    cur = b0
    idx = 0
    while cur < b1 - 1e-4:
        img = render_playthrough_frame(
            phrase, playhead_beat=cur, beat_window=(b0, b1), chord_slots=chord_slots,
            scale_root_pc=scale_root_pc, scale_name=scale_name, fret_min=fret_min, fret_max=fret_max,
            width=width,
        )
        p = os.path.join(out_dir, f"{prefix}_{idx:03d}.png")
        cv2.imwrite(p, img)
        saved_paths.append(p)
        cur += beats_step
        idx += 1
    return saved_paths
```

#### 7. `main.py`

```python
"""
main.py
-------
Demonstration suite for the guitar_viz OpenCV component library.
Generates high-resolution white-background PNGs and Storyboards (NO MP4s)
inside ./example_outputs/.
"""

import os
import cv2

from guitar_viz import (
    GuitarNoteEvent, GuitarPhrase, STANDARD_TUNING, export_playthrough_frames, render_chord_library_sheet,
    render_color_reference_sheet, render_playthrough_frame, render_scale_fretboard_sheet,
    render_storyboard_sheet,
)


def build_blues_rock_solo() -> GuitarPhrase:
    events = [
        # Bar 1: Ascending A Minor Pentatonic phrase -> full bend -> high peak
        GuitarNoteEvent(0.0, 0.5, 3, 7, finger=3, chord_label="Am7"),
        GuitarNoteEvent(0.5, 0.5, 2, 5, finger=1),
        GuitarNoteEvent(1.0, 0.5, 2, 7, technique="slide_up", target_fret=9, finger=3, cue="Slide"),
        GuitarNoteEvent(1.5, 0.5, 2, 9, finger=3),
        GuitarNoteEvent(2.0, 1.0, 1, 8, technique="bend_full", target_fret=10, finger=2, cue="Full Bend"),
        GuitarNoteEvent(3.0, 0.5, 0, 5, finger=1),
        GuitarNoteEvent(3.5, 0.5, 0, 8, finger=4),

        # Bar 2: Fast 16th pull-off cascade -> hammer-on -> sustained vibrato root
        GuitarNoteEvent(4.0, 0.25, 0, 8, finger=4, chord_label="D7"),
        GuitarNoteEvent(4.25, 0.25, 0, 5, technique="pull", finger=1),
        GuitarNoteEvent(4.5, 0.25, 1, 8, finger=4),
        GuitarNoteEvent(4.75, 0.25, 1, 5, technique="pull", finger=1),
        GuitarNoteEvent(5.0, 0.5, 2, 5, finger=1),
        GuitarNoteEvent(5.5, 0.5, 2, 7, technique="hammer", finger=3),
        GuitarNoteEvent(6.0, 2.0, 3, 7, technique="vibrato", finger=3, chord_label="Am7", cue="Vibrato"),
    ]
    return GuitarPhrase(
        title="A Minor Blues-Rock Lead Solo",
        subtitle="Box 1 + Extension  •  Bends, Slides, Pull-Offs, Hammer-Ons & Vibrato", tempo_bpm=104,
        time_sig=(4, 4), key_sig="Am", tuning=list(STANDARD_TUNING), tuning_name="Standard (EADGBE)",
        events=events,
    )


def build_classic_rock_riff() -> GuitarPhrase:
    events = [
        # Bar 1: E5 -> palm mutes -> G5 -> A5 -> D5
        GuitarNoteEvent(0.0, 0.5, 5, 0, finger=0, chord_label="E5"),
        GuitarNoteEvent(0.0, 0.5, 4, 2, finger=1),
        GuitarNoteEvent(0.5, 0.5, 5, 0, technique="palm_mute", finger=0),
        GuitarNoteEvent(1.0, 0.5, 5, 0, technique="palm_mute", finger=0),
        GuitarNoteEvent(1.5, 0.5, 5, 3, finger=1, chord_label="G5"),
        GuitarNoteEvent(1.5, 0.5, 4, 5, finger=3),
        GuitarNoteEvent(2.0, 0.5, 5, 0, technique="palm_mute", finger=0),
        GuitarNoteEvent(2.5, 0.5, 5, 5, finger=1, chord_label="A5"),
        GuitarNoteEvent(2.5, 0.5, 4, 7, finger=3),
        GuitarNoteEvent(3.0, 1.0, 4, 5, finger=1, chord_label="D5"),
        GuitarNoteEvent(3.0, 1.0, 3, 7, finger=3),

        # Bar 2: Turnaround with half-step bend on low G
        GuitarNoteEvent(4.0, 0.5, 5, 0, finger=0, chord_label="E5"),
        GuitarNoteEvent(4.0, 0.5, 4, 2, finger=1),
        GuitarNoteEvent(4.5, 0.5, 5, 0, technique="palm_mute", finger=0),
        GuitarNoteEvent(5.0, 0.5, 4, 0, finger=0, chord_label="A5"),
        GuitarNoteEvent(5.0, 0.5, 3, 2, finger=1),
        GuitarNoteEvent(5.5, 0.5, 5, 3, finger=1, chord_label="G5"),
        GuitarNoteEvent(5.5, 0.5, 4, 5, finger=3),
        GuitarNoteEvent(6.0, 0.5, 5, 3, technique="bend_half", finger=2, cue="1/2 Bend"),
        GuitarNoteEvent(6.5, 0.5, 5, 0, finger=0),
        GuitarNoteEvent(7.0, 1.0, 5, 0, finger=0, chord_label="E5"),
        GuitarNoteEvent(7.0, 1.0, 4, 2, finger=1),
    ]
    return GuitarPhrase(
        title="Driving Classic Rock Power Riff",
        subtitle="Syncopated E5 - G5 - A5 - D5 Groove with Palm-Muted Low E Pedal", tempo_bpm=126,
        time_sig=(4, 4), key_sig="Em", tuning=list(STANDARD_TUNING), tuning_name="Standard (EADGBE)",
        events=events,
    )


def build_chord_melody_arpeggio() -> tuple[GuitarPhrase, list[tuple[float, float, str]]]:
    events = [
        # Beats 0..2: Am arpeggio
        GuitarNoteEvent(0.0, 0.5, 4, 0, finger=0, chord_label="Am"),
        GuitarNoteEvent(0.5, 0.5, 3, 2, finger=2),
        GuitarNoteEvent(1.0, 0.5, 2, 2, finger=3),
        GuitarNoteEvent(1.5, 0.5, 1, 1, finger=1),

        # Beats 2..4: F arpeggio
        GuitarNoteEvent(2.0, 0.5, 3, 3, finger=3, chord_label="F"),
        GuitarNoteEvent(2.5, 0.5, 2, 2, finger=2),
        GuitarNoteEvent(3.0, 0.5, 1, 1, finger=1),
        GuitarNoteEvent(3.5, 0.5, 0, 1, finger=1),

        # Beats 4..6: C arpeggio
        GuitarNoteEvent(4.0, 0.5, 4, 3, finger=3, chord_label="C"),
        GuitarNoteEvent(4.5, 0.5, 3, 2, finger=2),
        GuitarNoteEvent(5.0, 0.5, 2, 0, finger=0),
        GuitarNoteEvent(5.5, 0.5, 1, 1, finger=1),

        # Beats 6..8: G arpeggio + final chord ring
        GuitarNoteEvent(6.0, 0.5, 5, 3, finger=2, chord_label="G"),
        GuitarNoteEvent(6.5, 0.5, 3, 0, finger=0),
        GuitarNoteEvent(7.0, 1.0, 5, 3, finger=2),
        GuitarNoteEvent(7.0, 1.0, 2, 0, finger=0),
        GuitarNoteEvent(7.0, 1.0, 1, 3, finger=3),
        GuitarNoteEvent(7.0, 1.0, 0, 3, finger=4),
    ]
    phrase = GuitarPhrase(
        title="Pop-Rock Arpeggio Progression (Am - F - C - G)",
        subtitle="Cross-picking Chord Melody synced to Live Chord Voicing Strip & Fretboard", tempo_bpm=92,
        time_sig=(4, 4), key_sig="C", tuning=list(STANDARD_TUNING), tuning_name="Standard (EADGBE)",
        events=events,
    )
    chord_slots = [
        (0.0, 2.0, "Am"),
        (2.0, 4.0, "F"),
        (4.0, 6.0, "C"),
        (6.0, 8.0, "G"),
    ]
    return phrase, chord_slots


def main(out_dir: str = "example_outputs") -> None:
    os.makedirs(out_dir, exist_ok=True)

    # 1. Color Wheel & String Color Standard Poster
    ref_img = render_color_reference_sheet(width=2000)
    cv2.imwrite(os.path.join(out_dir, "01_color_wheel_and_strings.png"), ref_img)

    # 2. Guitar Chord Diagrams & Strumming Patterns Sheet
    chord_sheet = render_chord_library_sheet(
        ["C", "G", "D", "A", "E", "Am", "Em", "Dm", "F", "Bm", "Am7", "G7", "Cadd9", "E7#9", "A5"], cols=5,
        width=2400,
    )
    cv2.imwrite(os.path.join(out_dir, "02_chord_library_sheet.png"), chord_sheet)

    # 3. Full-Neck Scale Fretboard Map (A Blues Scale)
    scale_sheet = render_scale_fretboard_sheet(
        root_pc=9, scale_name="Blues Scale", fret_min=0, fret_max=15, width=2400,  # A
    )
    cv2.imwrite(os.path.join(out_dir, "03_a_blues_scale_fretboard.png"), scale_sheet)

    # 4. Blues-Rock Solo: Single High-Res Synced Playthrough Frame (at the Full Bend!)
    solo = build_blues_rock_solo()
    solo_frame = render_playthrough_frame(
        solo, playhead_beat=2.0, scale_root_pc=9, scale_name="Minor Pentatonic", fret_min=0, fret_max=15,
        width=2400,
    )
    cv2.imwrite(os.path.join(out_dir, "04_solo_playthrough_bend.png"), solo_frame)

    # 5. Blues-Rock Solo: 6-Panel Complete Solo Storyboard Sheet
    solo_sb = render_storyboard_sheet(
        solo, key_beats=[0.0, 1.0, 2.0, 3.5, 4.25, 6.0], step_titles=[
            "STEP 01  •  Beat 1.0: Root A3 Pickup",
            "STEP 02  •  Beat 2.0: Slide D4 -> E4",
            "STEP 03  •  Beat 3.0: Full Bend on G4",
            "STEP 04  •  Beat 4.5: High Peak C5",
            "STEP 05  •  Bar 2 Beat 1.25: 16th Pull-Off",
            "STEP 06  •  Bar 2 Beat 3.0: Sustained Vibrato",
        ], scale_root_pc=9, scale_name="Minor Pentatonic", fret_min=0, fret_max=15, cols=2, panel_width=1540,
        storyboard_title="GUITAR SOLO STORYBOARD  —  A Minor Blues-Rock Lead",
    )
    cv2.imwrite(os.path.join(out_dir, "05_guitar_solo_storyboard.png"), solo_sb)

    # 6. Classic Rock Riff: Playthrough + 4-Panel Storyboard
    riff = build_classic_rock_riff()
    riff_slots = [([(0.0, 1.5), (4.0, 5.0), (6.5, 8.0)], "E5"), ([(1.5, 2.5), (5.5, 6.5)], "G5"), ([(2.5, 3.0), (5.0, 5.5)], "A5"), ([(3.0, 4.0)], "D5")]
    riff_frame = render_playthrough_frame(
        riff, playhead_beat=1.5, chord_slots=riff_slots, fret_min=0, fret_max=12, width=2400,
    )
    cv2.imwrite(os.path.join(out_dir, "06_rock_riff_playthrough.png"), riff_frame)

    riff_sb = render_storyboard_sheet(
        riff, key_beats=[0.0, 1.5, 3.0, 6.0], chord_slots=riff_slots, fret_min=0, fret_max=12, cols=2,
        panel_width=1540, storyboard_title="CLASSIC ROCK RIFF STORYBOARD  —  E5 / G5 / A5 / D5",
    )
    cv2.imwrite(os.path.join(out_dir, "07_rock_riff_storyboard.png"), riff_sb)

    # 7. Chord-Melody Arpeggio Progression (Synced with Chord Diagrams + Sheet + TAB + Fretboard)
    arp_phrase, arp_chords = build_chord_melody_arpeggio()
    arp_frame = render_playthrough_frame(
        arp_phrase, playhead_beat=4.5, chord_slots=arp_chords, scale_root_pc=0, scale_name="Major Scale",
        fret_min=0, fret_max=12, width=2400,
    )
    cv2.imwrite(os.path.join(out_dir, "08_chord_melody_playthrough.png"), arp_frame)

    # 8. Sequential PNG Playthrough Frame Sequence (PNGs only, NO mp4!)
    frames_dir = os.path.join(out_dir, "solo_playthrough_png_frames")
    exported = export_playthrough_frames(
        solo, out_dir=frames_dir, beats_step=0.5, scale_root_pc=9, scale_name="Minor Pentatonic", fret_min=0,
        fret_max=15, width=2000, prefix="solo_beat",
    )
    print(f"Generated 8 showcase PNGs & storyboards + {len(exported)} sequential PNG frames in ./{out_dir}/")


if __name__ == "__main__":
    main()
```

---

### Running & Generated Outputs

Run `python main.py` to regenerate everything in `./example_outputs/`:

- `01_color_wheel_and_strings.png` — 12-note equidistant Chromatic Color Wheel + 6-string color legend & articulation reference
- `02_chord_library_sheet.png` — 15 chord diagram cards (`C`, `G`, `D`, `A`, `E`, `Am`, `Em`, `Dm`, `F`, `Bm`, `Am7`, `G7`, `Cadd9`, `E7#9`, `A5`) with finger numbers, barres, color-coded strings, note names, and strum patterns
- `03_a_blues_scale_fretboard.png` — Full-neck fretboard maps showing A Blues Scale by both pitch note names and scale degrees
- `04_solo_playthrough_bend.png` — High-res synced playthrough frame on the full bend of the A Minor Blues-Rock Solo
- `05_guitar_solo_storyboard.png` — 6-panel solo storyboard sheet tracking beats across sheet music, TAB, and fretboard
- `06_rock_riff_playthrough.png` — Classic Rock power-chord riff synced with chord cards, palm-mute markers, sheet music, TAB, and fretboard
- `07_rock_riff_storyboard.png` — 4-panel classic rock riff storyboard
- `08_chord_melody_playthrough.png` — Arpeggio progression (`Am – F – C – G`) synced across chord cards, sheet music, TAB, and fretboard
- `solo_playthrough_png_frames/solo_beat_000.png ... solo_beat_015.png` — 16 sequential playthrough PNG frames (stepped every `0.5` beats; zero MP4s)
