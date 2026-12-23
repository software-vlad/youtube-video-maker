# #!/usr/bin/env python3
# """
# VOCAL_TRAINER_LIB.PY — Standalone Vocal Training, Microphone DSP & Scoring Library
# ====================================================================================
# Pure audio/DSP/musicology engine (zero OpenCV/GUI dependencies) designed to run
# real-time singing & vocal-solo training games over a subtle, register-isolated
# backing track synthesized with synth.py.
# """

# from __future__ import annotations

# import bisect
# import json
# import math
# import os
# import sys
# import tempfile
# import threading
# import time
# from collections import deque
# from dataclasses import dataclass
# from typing import Any, Deque, Dict, List, Optional, Tuple, Union

# import numpy as np
# from scipy import signal

# # Automatically discover synth.py in current or parent folders
# _HERE = os.path.dirname(os.path.abspath(__file__))
# for _cand in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
#     if os.path.isfile(os.path.join(_cand, "synth.py")) and _cand not in sys.path:
#         sys.path.insert(0, _cand)
#         break

# from synth import (
#     AmpConfig,
#     AmpRig,
#     AudioMixer,
#     DSP,
#     DrumEngine,
#     DrumHit,
#     DrumKitSpec,
#     EQBand,
#     FDNReverb,
#     GuitarSpec,
#     NoteEvent,
#     ParametricEQ,
#     PhysicalGuitarEngine,
#     PianoEngine,
#     PianoSpec,
#     TUNINGS,
#     Theory,
# )

# SR = 44100
# NOTE_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# NOTE_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


# # ==============================================================================
# # 1. VOCAL RANGE PROFILES & MUSIC THEORY HELPERS
# # ==============================================================================

# @dataclass(frozen=True)
# class VocalRangeProfile:
#     key: str
#     label: str
#     min_midi: int
#     max_midi: int
#     octave_free: bool
#     fmin_hz: float
#     fmax_hz: float


# VOCAL_RANGES: Dict[str, VocalRangeProfile] = {
#     "auto":     VocalRangeProfile("auto",     "Auto (Any Range)", 48, 79, True,  75.0,  1120.0),
#     "bass":     VocalRangeProfile("bass",     "Bass (E2-E4)",     40, 64, False, 72.0,  430.0),
#     "baritone": VocalRangeProfile("baritone", "Baritone (G2-G4)", 43, 67, False, 82.0,  510.0),
#     "tenor":    VocalRangeProfile("tenor",    "Tenor (C3-C5)",    48, 72, False, 108.0, 660.0),
#     "alto":     VocalRangeProfile("alto",     "Alto (F3-F5)",     53, 77, False, 145.0, 840.0),
#     "mezzo":    VocalRangeProfile("mezzo",    "Mezzo (A3-A5)",    57, 81, False, 185.0, 1020.0),
#     "soprano":  VocalRangeProfile("soprano",  "Soprano (C4-C6)",  60, 84, False, 215.0, 1220.0),
# }
# RANGE_ORDER: Tuple[str, ...] = ("auto", "bass", "baritone", "tenor", "alto", "mezzo", "soprano")


# def pc_name(pc: int, prefer_flats: bool = False) -> str:
#     return (NOTE_FLAT if prefer_flats else NOTE_SHARP)[int(pc) % 12]


# def midi_to_name(midi: Union[int, float], prefer_flats: bool = False) -> str:
#     m_int = int(round(float(midi)))
#     octv = (m_int // 12) - 1
#     return f"{pc_name(m_int % 12, prefer_flats)}{octv}"


# def freq_to_midi(hz: float) -> float:
#     if hz <= 1.0:
#         return 0.0
#     return 69.0 + 12.0 * math.log2(hz / 440.0)


# def midi_to_freq(midi: float) -> float:
#     return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


# def evaluate_pitch_error(
#     sung_midi: float,
#     target_midi: float,
#     octave_free: bool = True,
# ) -> Tuple[float, float, int]:
#     """
#     Compare sung MIDI vs target MIDI.
#     Returns (cents_error, folded_sung_midi, octave_shift_applied).
#     """
#     if octave_free:
#         oct_shift = int(round((target_midi - sung_midi) / 12.0))
#         eff_midi = sung_midi + 12.0 * oct_shift
#     else:
#         oct_shift = 0
#         eff_midi = sung_midi
#     cents_err = (eff_midi - target_midi) * 100.0
#     return cents_err, eff_midi, oct_shift


# def recommend_range_for_midi(center_midi: float) -> str:
#     if center_midi < 51.0:
#         return "bass"
#     if center_midi < 56.0:
#         return "baritone"
#     if center_midi < 61.5:
#         return "tenor"
#     if center_midi < 66.5:
#         return "alto"
#     if center_midi < 71.0:
#         return "mezzo"
#     return "soprano"


# def classify_register(midi: float, profile: VocalRangeProfile) -> str:
#     if midi <= 1.0:
#         return ""
#     span = max(12.0, float(profile.max_midi - profile.min_midi))
#     rel = (midi - profile.min_midi) / span
#     if rel < 0.42:
#         return "CHEST"
#     if rel < 0.78:
#         return "MIX"
#     return "HEAD"


# # ==============================================================================
# # 2. SONG DATA MODEL & COMPILER
# # ==============================================================================

# @dataclass(frozen=True)
# class ChordDef:
#     name: str
#     root_pc: int
#     triad_pcs: Tuple[int, ...]
#     color_pcs: Tuple[int, ...]
#     bass_root: str
#     voicing: Tuple[int, ...]


# @dataclass(frozen=True)
# class ChordSlot:
#     slot_idx: int
#     bar_idx: int
#     sec_idx: int
#     t0: float
#     t1: float
#     beat0: float
#     dur_beats: float
#     chord_name: str


# @dataclass
# class VocalNote:
#     note_idx: int
#     bar_idx: int
#     sec_idx: int
#     t0: float
#     t1: float
#     dur_s: float
#     beat0: float
#     dur_beats: float
#     midi: float
#     label: str
#     syllable: str
#     word_end: bool = True
#     art: str = "normal"
#     slide_to_midi: Optional[float] = None
#     vib_depth_cents: float = 28.0
#     is_solo_riff: bool = False


# @dataclass(frozen=True)
# class VocalBar:
#     bar_idx: int
#     bar_num: int
#     sec_idx: int
#     t0: float
#     t1: float
#     chords: List[ChordSlot]
#     notes: List[VocalNote]
#     lyric_line: str
#     lyric_next: str
#     solo_mode: Optional[str]
#     is_final_hit: bool
#     is_final_sustain: bool
#     raw_dict: Dict[str, Any]


# @dataclass(frozen=True)
# class VocalSection:
#     sec_idx: int
#     id: int
#     name: str
#     subtitle: str
#     kind: str
#     color_hex: str
#     scale_name: str
#     scale_pcs: Tuple[int, ...]
#     prefer_flats: bool
#     drum_groove: str
#     bass_pattern: str
#     dyn: float
#     tip: str
#     t0: float
#     t1: float
#     bar_start_idx: int
#     bar_end_idx: int


# @dataclass
# class VocalSong:
#     raw: Dict[str, Any]
#     source_path: str
#     title: str
#     artist: str
#     genre: str
#     difficulty: int
#     description: str
#     bpm: float
#     spb: float
#     beats_per_bar: int
#     time_sig_den: int
#     count_in_beats: int
#     key_label: str
#     prefer_flats: bool
#     transpose_st: int
#     tempo_scale: float
#     chords: Dict[str, ChordDef]
#     sections: List[VocalSection]
#     bars: List[VocalBar]
#     slots: List[ChordSlot]
#     notes: List[VocalNote]
#     note_t0s: List[float]
#     slot_t0s: List[float]
#     bar_t0s: List[float]
#     ci_end_s: float
#     total_dur_s: float
#     vocal_min_midi: float
#     vocal_max_midi: float
#     has_vocal_solo: bool


# class VocalSongCompiler:
#     @staticmethod
#     def _adapt_jam_backing(raw: Dict[str, Any]) -> Dict[str, Any]:
#         meta = raw["meta"]
#         open_midis = [int(round(Theory.note_to_midi(n))) for n in meta["tuning_notes"]]
#         out_chords: Dict[str, Any] = {}
#         for cname, cd in raw["chords"].items():
#             out_chords[cname] = {
#                 "root_pc": int(cd["root_pc"]) % 12,
#                 "triad_pcs": [int(x) % 12 for x in cd["triad_pcs"]],
#                 "color_pcs": [int(x) % 12 for x in cd.get("color_pcs", [])],
#                 "bass_root": str(cd.get("bass_root", "C2")),
#                 "voicing": list(cd.get("voicing", [])),
#             }

#         fallback_cname = next(iter(out_chords))
#         out_secs: List[Dict[str, Any]] = []
#         for s_idx, sec in enumerate(raw["sections"]):
#             out_bars: List[Dict[str, Any]] = []
#             for b_raw in sec["bars"]:
#                 notes_list: List[Dict[str, Any]] = []
#                 if b_raw.get("lead_cue"):
#                     for cn in b_raw["lead_cue"]:
#                         si = int(cn["s"])
#                         if 0 <= si < len(open_midis):
#                             notes_list.append({
#                                 "beat": float(cn["beat"]),
#                                 "dur": float(cn["dur"]),
#                                 "note": midi_to_name(open_midis[si] + int(cn["f"])),
#                                 "syllable": "Ooh",
#                                 "art": "vibrato" if float(cn.get("vib", 0)) > 0 else "normal",
#                             })
#                     solo_m: Optional[str] = "guided_riff"
#                 elif b_raw.get("lyric_words"):
#                     words = b_raw["lyric_words"]
#                     cname_0 = b_raw["chords"][0]["chord"] if b_raw.get("chords") else fallback_cname
#                     tpcs = out_chords[cname_0]["triad_pcs"]
#                     for wi, wd in enumerate(words):
#                         nb = float(wd["beat"])
#                         nxt_b = float(words[wi + 1]["beat"]) if wi + 1 < len(words) else float(meta["time_sig"][0])
#                         pc = tpcs[wi % len(tpcs)]
#                         m_val = 60 + pc
#                         if m_val > 67:
#                             m_val -= 12
#                         notes_list.append({
#                             "beat": nb,
#                             "dur": max(0.35, min(1.8, (nxt_b - nb) * 0.85)),
#                             "note": midi_to_name(m_val),
#                             "syllable": str(wd["text"]),
#                             "art": "normal",
#                         })
#                     solo_m = None
#                 else:
#                     solo_m = "improv_zone"

#                 out_bars.append({
#                     "chords": b_raw["chords"],
#                     "lyric_line": b_raw.get("lyric_line", ""),
#                     "lyric_next": b_raw.get("lyric_next", ""),
#                     "solo_mode": solo_m,
#                     "notes": notes_list,
#                     "is_final_hit": bool(b_raw.get("is_final_hit", False)),
#                     "is_final_sustain": bool(b_raw.get("is_final_sustain", False)),
#                 })

#             is_voc = bool(sec.get("is_vocal", True))
#             out_secs.append({
#                 "id": int(sec.get("id", s_idx + 1)),
#                 "name": str(sec["name"]),
#                 "subtitle": str(sec.get("subtitle", "")),
#                 "kind": "verse" if is_voc else "vocal_solo",
#                 "color_hex": str(sec.get("color_hex", "#38C2F8")),
#                 "scale": str(sec["scale"]),
#                 "drum_groove": str(sec.get("drum_groove", "")),
#                 "bass_pattern": str(sec.get("bass_pattern", "")),
#                 "dyn": float(sec.get("dyn", 0.85)),
#                 "tip": str(sec.get("play_zone", {}).get("tip", "")),
#                 "bars": out_bars,
#             })

#         return {
#             "schema": "vocal_trainer_v1",
#             "meta": {
#                 "title": meta["title"],
#                 "artist": meta.get("artist", ""),
#                 "genre": "Jam Adaptation",
#                 "difficulty": 3,
#                 "bpm": float(meta["bpm"]),
#                 "time_sig": meta.get("time_sig", [4, 4]),
#                 "key": meta.get("key", ""),
#                 "prefer_flats": False,
#                 "count_in_beats": int(meta.get("count_in_beats", 4)),
#                 "tail_s": float(meta.get("tail_s", 2.0)),
#                 "description": "Adapted from jam_backing_v1 chart.",
#             },
#             "chords": out_chords,
#             "scales": raw["scales"],
#             "audio_config": raw.get("audio_config", {}),
#             "drum_grooves": raw.get("drum_grooves", {}),
#             "bass_patterns": raw.get("bass_patterns", {}),
#             "sections": out_secs,
#         }

#     @staticmethod
#     def load_raw(json_path: str) -> Dict[str, Any]:
#         with open(os.path.abspath(json_path), "r", encoding="utf-8") as fh:
#             raw = json.load(fh)
#         schema = raw.get("schema")
#         if schema == "jam_backing_v1":
#             return VocalSongCompiler._adapt_jam_backing(raw)
#         if schema != "vocal_trainer_v1":
#             raise ValueError(f"Unsupported schema {schema!r} in {json_path}")
#         return raw

#     @staticmethod
#     def compile(
#         json_path: str,
#         transpose_st: int = 0,
#         tempo_scale: float = 1.0,
#     ) -> VocalSong:
#         abs_path = os.path.abspath(json_path)
#         raw = VocalSongCompiler.load_raw(abs_path)
#         meta = raw["meta"]

#         tempo_scale = float(np.clip(tempo_scale, 0.5, 1.5))
#         base_bpm = float(meta["bpm"])
#         bpm = base_bpm * tempo_scale
#         spb = 60.0 / bpm
#         ts = meta.get("time_sig", [4, 4])
#         bpb = int(ts[0])
#         ts_den = int(ts[1]) if len(ts) > 1 else 4
#         ci_beats = int(meta.get("count_in_beats", bpb))
#         prefer_flats = bool(meta.get("prefer_flats", False))

#         orig_key = str(meta.get("key", ""))
#         key_label = orig_key if transpose_st == 0 else f"{orig_key} ({transpose_st:+d}st)"

#         chords: Dict[str, ChordDef] = {}
#         for cname, cd in raw["chords"].items():
#             rpc = (int(cd["root_pc"]) + transpose_st) % 12
#             tpcs = tuple((int(x) + transpose_st) % 12 for x in cd["triad_pcs"])
#             cpcs = tuple((int(x) + transpose_st) % 12 for x in cd.get("color_pcs", []))
#             raw_b_midi = Theory.note_to_midi(cd.get("bass_root", "C2")) + transpose_st
#             chords[cname] = ChordDef(
#                 name=cname,
#                 root_pc=rpc,
#                 triad_pcs=tpcs,
#                 color_pcs=cpcs,
#                 bass_root=midi_to_name(raw_b_midi, prefer_flats),
#                 voicing=tuple(int(x) for x in cd.get("voicing", [])),
#             )

#         scales = raw["scales"]
#         sections: List[VocalSection] = []
#         bars: List[VocalBar] = []
#         slots: List[ChordSlot] = []
#         notes: List[VocalNote] = []

#         t = ci_beats * spb
#         ci_end_s = t
#         cur_beat = float(ci_beats)
#         bar_idx = 0
#         slot_idx = 0
#         note_idx = 0
#         has_vocal_solo = False

#         for s_idx, sec in enumerate(raw["sections"]):
#             sec_t0 = t
#             b_start = bar_idx
#             sc_def = scales[sec["scale"]]
#             sc_pcs = tuple((int(x) + transpose_st) % 12 for x in sc_def["pcs"])
#             sec_kind = str(sec.get("kind", "verse"))
#             sec_flats = bool(sc_def.get("prefer_flats", prefer_flats))

#             for b_raw in sec["bars"]:
#                 b_t0 = t
#                 b_t1 = b_t0 + bpb * spb
#                 b_chords: List[ChordSlot] = []
#                 for c_item in b_raw["chords"]:
#                     cb0 = float(c_item["beat"])
#                     cdur = float(c_item["dur"])
#                     cname = str(c_item["chord"])
#                     cs = ChordSlot(
#                         slot_idx=slot_idx,
#                         bar_idx=bar_idx,
#                         sec_idx=s_idx,
#                         t0=b_t0 + cb0 * spb,
#                         t1=b_t0 + (cb0 + cdur) * spb,
#                         beat0=cur_beat + cb0,
#                         dur_beats=cdur,
#                         chord_name=cname,
#                     )
#                     slots.append(cs)
#                     b_chords.append(cs)
#                     slot_idx += 1

#                 solo_mode = b_raw.get("solo_mode")
#                 if solo_mode in ("guided_riff", "improv_zone") or sec_kind == "vocal_solo":
#                     has_vocal_solo = True

#                 b_notes: List[VocalNote] = []
#                 for nr in b_raw.get("notes", []):
#                     nb0 = float(nr["beat"])
#                     ndur_b = float(nr["dur"])
#                     n_midi = Theory.note_to_midi(nr["note"]) + transpose_st
#                     sl_to = (Theory.note_to_midi(nr["slide_to"]) + transpose_st) if nr.get("slide_to") else None
#                     vn = VocalNote(
#                         note_idx=note_idx,
#                         bar_idx=bar_idx,
#                         sec_idx=s_idx,
#                         t0=b_t0 + nb0 * spb,
#                         t1=b_t0 + (nb0 + ndur_b) * spb,
#                         dur_s=max(0.06, ndur_b * spb),
#                         beat0=cur_beat + nb0,
#                         dur_beats=ndur_b,
#                         midi=n_midi,
#                         label=midi_to_name(n_midi, sec_flats),
#                         syllable=str(nr.get("syllable", "")),
#                         word_end=bool(nr.get("word_end", True)),
#                         art=str(nr.get("art", "normal")),
#                         slide_to_midi=sl_to,
#                         vib_depth_cents=float(nr.get("vib_depth_cents", 28.0)),
#                         is_solo_riff=(solo_mode == "guided_riff" or sec_kind == "vocal_solo"),
#                     )
#                     notes.append(vn)
#                     b_notes.append(vn)
#                     note_idx += 1

#                 bars.append(VocalBar(
#                     bar_idx=bar_idx,
#                     bar_num=bar_idx + 1,
#                     sec_idx=s_idx,
#                     t0=b_t0,
#                     t1=b_t1,
#                     chords=b_chords,
#                     notes=b_notes,
#                     lyric_line=str(b_raw.get("lyric_line", "")),
#                     lyric_next=str(b_raw.get("lyric_next", "")),
#                     solo_mode=solo_mode,
#                     is_final_hit=bool(b_raw.get("is_final_hit", False)),
#                     is_final_sustain=bool(b_raw.get("is_final_sustain", False)),
#                     raw_dict=b_raw,
#                 ))
#                 t = b_t1
#                 cur_beat += bpb
#                 bar_idx += 1

#             sections.append(VocalSection(
#                 sec_idx=s_idx,
#                 id=int(sec.get("id", s_idx + 1)),
#                 name=str(sec["name"]),
#                 subtitle=str(sec.get("subtitle", "")),
#                 kind=sec_kind,
#                 color_hex=str(sec.get("color_hex", "#38C2F8")),
#                 scale_name=str(sc_def["name"]),
#                 scale_pcs=sc_pcs,
#                 prefer_flats=sec_flats,
#                 drum_groove=str(sec.get("drum_groove", "")),
#                 bass_pattern=str(sec.get("bass_pattern", "")),
#                 dyn=float(sec.get("dyn", 0.85)),
#                 tip=str(sec.get("tip", "")),
#                 t0=sec_t0,
#                 t1=t,
#                 bar_start_idx=b_start,
#                 bar_end_idx=bar_idx - 1,
#             ))

#         notes.sort(key=lambda vn: vn.t0)
#         for idx_n, vn in enumerate(notes):
#             vn.note_idx = idx_n
#         slots.sort(key=lambda cs: cs.t0)

#         tail_s = float(meta.get("tail_s", 2.0)) / tempo_scale
#         total_dur_s = t + max(0.3, tail_s)
#         if notes:
#             v_min = min(n.midi for n in notes)
#             v_max = max(n.midi for n in notes)
#         else:
#             v_min, v_max = 57.0, 72.0

#         return VocalSong(
#             raw=raw,
#             source_path=abs_path,
#             title=str(meta["title"]),
#             artist=str(meta.get("artist", "")),
#             genre=str(meta.get("genre", "Vocal Training")),
#             difficulty=int(meta.get("difficulty", 2)),
#             description=str(meta.get("description", "")),
#             bpm=bpm,
#             spb=spb,
#             beats_per_bar=bpb,
#             time_sig_den=ts_den,
#             count_in_beats=ci_beats,
#             key_label=key_label,
#             prefer_flats=prefer_flats,
#             transpose_st=transpose_st,
#             tempo_scale=tempo_scale,
#             chords=chords,
#             sections=sections,
#             bars=bars,
#             slots=slots,
#             notes=notes,
#             note_t0s=[n.t0 for n in notes],
#             slot_t0s=[s.t0 for s in slots],
#             bar_t0s=[b.t0 for b in bars],
#             ci_end_s=ci_end_s,
#             total_dur_s=total_dur_s,
#             vocal_min_midi=v_min,
#             vocal_max_midi=v_max,
#             has_vocal_solo=has_vocal_solo,
#         )


# def compute_auto_transpose(song: VocalSong, profile: VocalRangeProfile) -> int:
#     if not song.notes:
#         return 0
#     midis = np.array([n.midi for n in song.notes], dtype=np.float64)
#     med = float(np.median(midis))
#     target_mid = 0.5 * (profile.min_midi + profile.max_midi)
#     raw_shift = int(round(target_mid - med))
#     return int(np.clip(raw_shift, -12, 12))


# def discover_song_catalog(songs_dir: str) -> List[Dict[str, Any]]:
#     items: List[Dict[str, Any]] = []
#     if not os.path.isdir(songs_dir):
#         return items
#     for fname in sorted(os.listdir(songs_dir)):
#         if not fname.lower().endswith(".json"):
#             continue
#         fpath = os.path.join(songs_dir, fname)
#         try:
#             s = VocalSongCompiler.compile(fpath)
#             items.append({
#                 "path": fpath,
#                 "filename": fname,
#                 "title": s.title,
#                 "artist": s.artist,
#                 "genre": s.genre,
#                 "difficulty": s.difficulty,
#                 "bpm": s.bpm,
#                 "key": s.key_label,
#                 "prefer_flats": s.prefer_flats,
#                 "duration_s": s.total_dur_s,
#                 "n_notes": len(s.notes),
#                 "has_vocal_solo": s.has_vocal_solo,
#                 "vocal_min_midi": s.vocal_min_midi,
#                 "vocal_max_midi": s.vocal_max_midi,
#                 "range_str": f"{midi_to_name(s.vocal_min_midi, s.prefer_flats)}-{midi_to_name(s.vocal_max_midi, s.prefer_flats)}",
#                 "description": s.description,
#             })
#         except Exception:
#             continue
#     return items


# # ==============================================================================
# # 3. SPEAKER-SAFE BACKING SYNTHESIZER
# # ==============================================================================

# class SpeakerSafeBackingRenderer:
#     def __init__(
#         self,
#         song: VocalSong,
#         range_profile: VocalRangeProfile,
#         speaker_safe: bool = True,
#         sr: int = SR,
#     ) -> None:
#         self.song = song
#         self.profile = range_profile
#         self.speaker_safe = speaker_safe
#         self.sr = sr

#     @staticmethod
#     def _sub_vocal_bass_midi(bass_root_str: str, max_bass_midi: float) -> float:
#         m = Theory.note_to_midi(bass_root_str)
#         while m > max_bass_midi:
#             m -= 12.0
#         while m < 26.0:
#             m += 12.0
#         return float(np.clip(m, 26.0, max_bass_midi))

#     def render_backing(
#         self,
#         metronome: bool = False,
#         compute_spectrum_fps: int = 30,
#     ) -> Tuple[np.ndarray, np.ndarray]:
#         t0 = time.time()
#         song = self.song
#         spb = song.spb
#         acfg = song.raw.get("audio_config", {})
#         dk = acfg.get("drum_kit", {})

#         if self.speaker_safe:
#             vocal_lo_hz = max(72.0, self.profile.fmin_hz)
#             vocal_hi_hz = min(1300.0, self.profile.fmax_hz)
#             sub_lpf_hz = float(np.clip(vocal_lo_hz * 1.15 if vocal_lo_hz < 100 else 145.0, 92.0, 155.0))
#             max_bass_midi = float(np.clip(freq_to_midi(sub_lpf_hz * 0.52), 34.0, 41.0))
#             chime_hpf_hz = float(np.clip(vocal_hi_hz * 1.15, 1180.0, 1550.0))
#             chime_min_midi = float(min(87.0, np.ceil(freq_to_midi(chime_hpf_hz * 1.08))))
#         else:
#             max_bass_midi = 43.0
#             sub_lpf_hz = 2200.0
#             chime_hpf_hz = 135.0
#             chime_min_midi = 56.0

#         drum_spec = DrumKitSpec(
#             name="vocal_studio_kit",
#             kick_gain=float(dk.get("kick_gain", 0.90)),
#             snare_gain=float(dk.get("snare_gain", 0.72 if self.speaker_safe else 0.86)),
#             rim_gain=float(dk.get("rim_gain", 0.74)),
#             hat_gain=float(dk.get("hat_gain", 0.74)),
#             cymbal_gain=float(dk.get("cymbal_gain", 0.65)),
#             kick_hz=(120.0, 46.0) if self.speaker_safe else (150.0, 50.0),
#             kick_decay=0.12 if self.speaker_safe else 0.14,
#             snare_hz=(186.0, 3800.0),
#             snare_decay=0.11 if self.speaker_safe else 0.14,
#             hat_c_decay=0.042,
#             hat_o_decay=0.38 if self.speaker_safe else 0.48,
#             click_hz=float(dk.get("click_hz", 1550.0)),
#         )
#         drum_eng = DrumEngine(kit=drum_spec, sr=self.sr, seed=404)
#         drum_hits: List[DrumHit] = []

#         for b in range(song.count_in_beats):
#             drum_hits.append(DrumHit(b * spb, "click_hi" if b == 0 else "click", 0.82))
#             if b % 2 == 0:
#                 drum_hits.append(DrumHit(b * spb, "hihat_pedal", 0.42, -0.25))

#         if metronome:
#             for bar in song.bars:
#                 for b in range(song.beats_per_bar):
#                     drum_hits.append(DrumHit(bar.t0 + b * spb, "click_hi" if b == 0 else "click", 0.44))

#         drum_grooves = song.raw.get("drum_grooves", {})
#         for sec in song.sections:
#             grv = drum_grooves.get(sec.drum_groove)
#             if grv is None:
#                 continue
#             if grv.get("crash_on_start"):
#                 drum_hits.append(DrumHit(sec.t0, "crash", 0.65 * sec.dyn, -0.3))
#             for b_i in range(sec.bar_start_idx, sec.bar_end_idx + 1):
#                 bar = song.bars[b_i]
#                 if bar.is_final_sustain:
#                     continue
#                 if bar.is_final_hit:
#                     drum_hits.append(DrumHit(bar.t0, "kick", 0.85 * sec.dyn, 0.0))
#                     drum_hits.append(DrumHit(bar.t0, "crash", 0.72 * sec.dyn, -0.3))
#                     continue
#                 for dh in grv.get("hits", []):
#                     hb = float(dh["beat"])
#                     if hb >= song.beats_per_bar - 0.01:
#                         continue
#                     piece = str(dh["piece"])
#                     if self.speaker_safe and piece in ("tom_high", "tom_mid", "tom_low"):
#                         piece = "sidestick"
#                     drum_hits.append(DrumHit(
#                         bar.t0 + hb * spb,
#                         piece,
#                         float(dh["vel"]) * sec.dyn,
#                         float(dh.get("pan", 0.0)),
#                     ))

#         mixer = AudioMixer(sr=self.sr, duration_s=song.total_dur_s + 0.4)
#         if drum_hits:
#             drum_audio = drum_eng.render(drum_hits, total_duration_s=song.total_dur_s)
#             if self.speaker_safe:
#                 drum_audio = ParametricEQ([
#                     EQBand("peak", 240.0, -10.0, 0.8),
#                     EQBand("peak", 520.0, -10.0, 0.8),
#                     EQBand("peak", 880.0, -8.0, 0.8),
#                 ], sr=self.sr).process(drum_audio)
#             mixer.add_track(drum_audio, gain=0.62 if self.speaker_safe else 0.88)

#         # 2. Bass Track
#         bass_pats = song.raw.get("bass_patterns", {})
#         bass_notes: List[NoteEvent] = []
#         for bar in song.bars:
#             sec = song.sections[bar.sec_idx]
#             if bar.is_final_sustain:
#                 continue
#             for slot in bar.chords:
#                 cdef = song.chords[slot.chord_name]
#                 b_root = self._sub_vocal_bass_midi(cdef.bass_root, max_bass_midi)
#                 if bar.is_final_hit:
#                     bass_notes.append(NoteEvent(slot.t0, min(2.4, song.beats_per_bar * spb), b_root, 0.82 * sec.dyn, ring_out_s=0.3))
#                     continue
#                 pat = bass_pats.get(sec.bass_pattern) or [
#                     {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
#                     {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.72},
#                 ]
#                 for bh in pat:
#                     hb = float(bh["beat"])
#                     if hb >= slot.dur_beats - 0.05:
#                         continue
#                     iv = float(bh.get("interval", 0))
#                     m_val = b_root + iv
#                     if self.speaker_safe:
#                         while m_val > max_bass_midi:
#                             m_val -= 12.0
#                         m_val = float(np.clip(m_val, 26.0, max_bass_midi))
#                     bass_notes.append(NoteEvent(
#                         start_s=slot.t0 + hb * spb,
#                         dur_s=max(0.06, float(bh["dur"]) * spb),
#                         midi=m_val,
#                         velocity=float(bh.get("vel", 0.80)) * sec.dyn,
#                         ring_out_s=0.10,
#                     ))

#         if bass_notes:
#             bass_notes.sort(key=lambda n: n.start_s)
#             for i in range(len(bass_notes) - 1):
#                 cur_n, nxt_n = bass_notes[i], bass_notes[i + 1]
#                 gap = nxt_n.start_s - cur_n.start_s
#                 if gap <= 0.015:
#                     cur_n.dur_s = max(0.03, gap * 0.8)
#                     cur_n.ring_out_s = 0.01
#                 elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
#                     cur_n.dur_s = max(0.04, gap - 0.012)
#                     cur_n.ring_out_s = 0.02
#             bass_eng = PhysicalGuitarEngine(
#                 GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=2.8, brightness=0.30 if self.speaker_safe else 0.56, pick_pos=0.25, body_mix=0.0),
#                 sr=self.sr, seed=107,
#             )
#             bass_raw = bass_eng.render(bass_notes, total_duration_s=song.total_dur_s)
#             if self.speaker_safe:
#                 bass_proc = ParametricEQ([
#                     EQBand("hpf", 34.0),
#                     EQBand("lpf", sub_lpf_hz),
#                     EQBand("lpf", sub_lpf_hz),
#                 ], sr=self.sr).process(bass_raw)
#                 mixer.add_track(bass_proc, gain=0.72)
#             else:
#                 bass_amp = AmpRig(AmpConfig(mode="bass_amp", drive=0.20, cab="bass_8x10", output_level=0.88), sr=self.sr)
#                 mixer.add_track(bass_amp.process(bass_raw), gain=0.84)

#         # 3. Chord Harmony Layer
#         chord_notes: List[NoteEvent] = []
#         for slot in song.slots:
#             bar = song.bars[slot.bar_idx]
#             sec = song.sections[slot.sec_idx]
#             if bar.is_final_sustain:
#                 continue
#             cdef = song.chords[slot.chord_name]
#             pcs = list(cdef.triad_pcs) + list(cdef.color_pcs[:1])
#             base_oct = chime_min_midi if self.speaker_safe else 48.0
#             for k_i, pc in enumerate(pcs[:4]):
#                 m = float(base_oct + ((pc - int(base_oct % 12)) % 12))
#                 while m < chime_min_midi and self.speaker_safe:
#                     m += 12.0
#                 if not self.speaker_safe and k_i > 0 and m < 58.0:
#                     m += 12.0
#                 dur_s = min(slot.dur_beats * spb * 0.85, 1.8 if self.speaker_safe else 3.2)
#                 chord_notes.append(NoteEvent(
#                     start_s=slot.t0 + k_i * 0.012,
#                     dur_s=max(0.15, dur_s),
#                     midi=float(np.clip(m, 48.0, 99.0)),
#                     velocity=(0.45 if self.speaker_safe else 0.65) * sec.dyn,
#                     ring_out_s=0.14 if self.speaker_safe else 0.25,
#                 ))

#         if chord_notes:
#             p_spec = PianoSpec(
#                 "harmony_chimes",
#                 "electric_piano",
#                 decay_s=1.4 if self.speaker_safe else 3.6,
#                 brightness=0.28 if self.speaker_safe else 0.58,
#             )
#             p_raw = PianoEngine(p_spec, sr=self.sr, seed=505).render(chord_notes, total_duration_s=song.total_dur_s)
#             if self.speaker_safe:
#                 p_proc = ParametricEQ([
#                     EQBand("hpf", chime_hpf_hz),
#                     EQBand("hpf", chime_hpf_hz),
#                     EQBand("lpf", 4800.0),
#                 ], sr=self.sr).process(p_raw)
#                 mixer.add_track(p_proc, gain=0.28)
#             else:
#                 p_proc = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4800.0)], sr=self.sr).process(p_raw)
#                 mixer.add_track(p_proc, gain=0.48)

#         # 4. Master
#         rev = FDNReverb(mix=0.05 if self.speaker_safe else 0.16, feedback=0.60 if self.speaker_safe else 0.76, sr=self.sr)
#         mix = mixer.master(reverb=rev, ceiling_db=-2.0 if self.speaker_safe else -1.0, target_duration_s=song.total_dur_s)

#         if self.speaker_safe:
#             pocket_eq = ParametricEQ([
#                 EQBand("peak", 210.0, -8.5, 0.75),
#                 EQBand("peak", 440.0, -8.5, 0.75),
#                 EQBand("peak", 820.0, -7.5, 0.75),
#             ], sr=self.sr)
#             mix = pocket_eq.process(mix)

#         spec = self._compute_spectrum(mix[:, 0], mix[:, 1], compute_spectrum_fps)
#         print(f"  [BackingSynth] Rendered {'SPEAKER-SAFE' if self.speaker_safe else 'HEADPHONES'} mix in {time.time() - t0:.2f}s ({len(mix)/self.sr:.1f}s)")
#         return mix.astype(np.float32), spec

#     def render_phrase_preview(self, t_start: float, duration_s: float = 5.0) -> np.ndarray:
#         song = self.song
#         t_end = t_start + duration_s
#         preview_notes: List[NoteEvent] = []
#         for vn in song.notes:
#             if vn.t1 >= t_start - 0.1 and vn.t0 <= t_end:
#                 rel_t = max(0.0, vn.t0 - t_start)
#                 preview_notes.append(NoteEvent(
#                     start_s=rel_t,
#                     dur_s=vn.dur_s,
#                     midi=vn.midi,
#                     velocity=0.78,
#                     ring_out_s=0.14,
#                 ))
#         if not preview_notes:
#             return np.zeros((int(0.2 * self.sr), 2), dtype=np.float32)
#         eng = PianoEngine(PianoSpec("guide_ep", "electric_piano", decay_s=2.4, brightness=0.58), sr=self.sr, seed=808)
#         raw = eng.render(preview_notes, total_duration_s=duration_s + 0.35)
#         return (raw * 0.55).astype(np.float32)

#     def _compute_spectrum(self, mix_l: np.ndarray, mix_r: np.ndarray, fps: int) -> np.ndarray:
#         win_len = 2048
#         hann = np.hanning(win_len)
#         freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
#         edges = np.geomspace(45.0, 6000.0, 17)
#         band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
#         for b in range(16):
#             m = (freqs >= edges[b]) & (freqs < edges[b + 1])
#             if np.any(m):
#                 band_mat[m, b] = 1.0 / float(np.sum(m))

#         n_frames = max(1, int(round(self.song.total_dur_s * fps)))
#         mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
#         spec = np.zeros((n_frames, 16), dtype=np.float32)
#         for s0 in range(0, n_frames, 512):
#             s1 = min(n_frames, s0 + 512)
#             starts = [min(len(mono) - win_len, int(round(k * self.sr / float(fps)))) for k in range(s0, s1)]
#             batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
#             mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
#             spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 1.1) / 3.0, 0.06, 1.0)
#         return spec


# # ==============================================================================
# # 4. REAL-TIME YIN PITCH TRACKER & SPEAKER-BLEED REJECTION
# # ==============================================================================

# @dataclass
# class PitchFrame:
#     t: float
#     voiced: bool
#     hz: float
#     midi: float
#     conf: float
#     rms: float
#     vib_hz: float
#     vib_cents: float
#     bleed_blocked: bool
#     center_midi: float = 0.0


# class YinPitchTracker:
#     def __init__(
#         self,
#         sr: int = SR,
#         win_size: int = 2048,
#         hop_size: int = 512,
#         fmin_hz: float = 75.0,
#         fmax_hz: float = 1120.0,
#     ) -> None:
#         self._lock = threading.Lock()
#         self.sr = sr
#         self.win_size = win_size
#         self.hop_size = hop_size
#         self.fmin_hz = float(fmin_hz)
#         self.fmax_hz = float(fmax_hz)

#         self.speaker_safe: bool = True
#         self.noise_floor_rms: float = 0.0032
#         self.bleed_ratio: float = 0.85
#         self.yin_thresh: float = 0.145
#         self.enable_echo_suppress: bool = True

#         self._bp_sos: np.ndarray = self._make_bp_sos(self.fmin_hz, self.fmax_hz)
#         self._mic_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0
#         self._ref_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0

#         self._mic_ring = np.zeros(win_size, dtype=np.float64)
#         self._ref_ring = np.zeros(8192, dtype=np.float64)
#         self._ref_rms_env: float = 0.0

#         self._recent_midis: Deque[float] = deque(maxlen=3)
#         self._vib_history: Deque[Tuple[float, float]] = deque(maxlen=42)
#         self._anchor_midi: Optional[float] = None
#         self._smooth_midi: float = 0.0
#         self._unvoiced_run: int = 100
#         self._voiced_state: bool = False
#         self._pending_leap: Optional[Tuple[float, float]] = None
#         self.last_frame = PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0)

#     def _make_bp_sos(self, fmin_hz: float, fmax_hz: float) -> np.ndarray:
#         lo = float(np.clip(max(60.0, fmin_hz * 0.90), 45.0, 600.0))
#         hi = float(np.clip(fmax_hz * 1.22, lo + 80.0, 0.46 * self.sr))
#         return DSP.butter_sos(4, (lo, hi), "band", self.sr)

#     def get_last_frame(self) -> PitchFrame:
#         with self._lock:
#             return self.last_frame

#     def set_speaker_safe(self, enabled: bool) -> None:
#         with self._lock:
#             self.speaker_safe = bool(enabled)
#             self.enable_echo_suppress = bool(enabled)

#     def set_range(self, fmin_hz: float, fmax_hz: float) -> None:
#         with self._lock:
#             self.fmin_hz = float(np.clip(fmin_hz, 55.0, 500.0))
#             self.fmax_hz = float(np.clip(fmax_hz, self.fmin_hz + 150.0, 1500.0))
#             self._bp_sos = self._make_bp_sos(self.fmin_hz, self.fmax_hz)
#             self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
#             self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0

#     def reset_buffers(self) -> None:
#         with self._lock:
#             self._mic_ring.fill(0.0)
#             self._ref_ring.fill(0.0)
#             self._ref_rms_env = 0.0
#             self._recent_midis.clear()
#             self._vib_history.clear()
#             self._anchor_midi = None
#             self._smooth_midi = 0.0
#             self._unvoiced_run = 100
#             self._voiced_state = False
#             self._pending_leap = None
#             self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
#             self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
#             self.last_frame = PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0)

#     @staticmethod
#     def _echo_suppress_core(mic_win: np.ndarray, ref_hist: np.ndarray) -> Tuple[np.ndarray, float, float]:
#         w = len(mic_win)
#         m_len = len(ref_hist)
#         if m_len < w or float(np.dot(ref_hist, ref_hist)) < 1e-10:
#             return mic_win, 0.0, 1.0

#         n_fft = 1 << (m_len + w - 1).bit_length()
#         corr = np.fft.irfft(
#             np.fft.rfft(mic_win[::-1], n=n_fft) * np.fft.rfft(ref_hist, n=n_fft),
#             n=n_fft,
#         )
#         valid_lags = m_len - w + 1
#         c_slice = corr[w - 1 : w - 1 + valid_lags]
#         if len(c_slice) == 0:
#             return mic_win, 0.0, 1.0

#         best_idx = int(np.argmax(np.abs(c_slice)))
#         aligned_ref = ref_hist[best_idx : best_idx + w]
#         r_e = float(np.dot(aligned_ref, aligned_ref))
#         m_e = float(np.dot(mic_win, mic_win))
#         if r_e < 1e-10 or m_e < 1e-10:
#             return mic_win, 0.0, 1.0

#         rho = abs(float(c_slice[best_idx])) / math.sqrt(r_e * m_e)
#         if rho <= 0.16:
#             return mic_win, rho, 1.0

#         m_rms = math.sqrt(m_e / w)
#         cols = [
#             ref_hist[best_idx + off : best_idx + off + w]
#             for off in (-2, -1, 0, 1, 2)
#             if 0 <= best_idx + off <= m_len - w
#         ]
#         if len(cols) >= 2:
#             R = np.column_stack(cols)
#             G = R.T @ R
#             G[np.diag_indices_from(G)] += (1e-4 * r_e / len(cols)) + 1e-10
#             try:
#                 h = np.linalg.solve(G, R.T @ mic_win)
#                 if float(np.dot(h, h)) <= 9.0:
#                     cleaned = mic_win - (R @ h)
#                     c_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
#                     return cleaned, rho, c_rms / max(1e-12, m_rms)
#             except np.linalg.LinAlgError:
#                 pass

#         alpha = float(np.clip(float(c_slice[best_idx]) / r_e, -2.5, 2.5))
#         cleaned = mic_win - alpha * aligned_ref
#         c_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
#         return cleaned, rho, c_rms / max(1e-12, m_rms)

#     def _echo_suppress(self, mic_win: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
#         cleaned, _, _ = self._echo_suppress_core(mic_win, ref_hist)
#         return cleaned

#     def _yin_candidates(self, x: np.ndarray) -> List[Tuple[float, float, float, float]]:
#         # Latest-anchored YIN: reversing x places the integration window at the newest samples
#         xr = x[::-1]
#         w = len(xr)
#         tau_min = max(4, int(math.floor(self.sr / self.fmax_hz)))
#         tau_max = min(w - 420, int(math.ceil(self.sr / self.fmin_hz)))
#         target_n_int = 1024 if self.fmin_hz < 95.0 else 900
#         n_int = min(target_n_int, w - tau_max - 1)
#         if tau_max <= tau_min + 2 or n_int < 400:
#             return []

#         seg_len = n_int + tau_max + 1
#         xf = xr[:seg_len] - np.mean(xr[:seg_len])
#         n_fft = 1 << (seg_len + n_int - 1).bit_length()
#         conv = np.fft.irfft(
#             np.fft.rfft(xf[:n_int][::-1], n=n_fft) * np.fft.rfft(xf, n=n_fft),
#             n=n_fft,
#         )
#         r = conv[n_int - 1 : n_int - 1 + tau_max + 1]

#         csum = np.concatenate(([0.0], np.cumsum(xf * xf)))
#         e1 = csum[n_int]
#         taus = np.arange(tau_max + 1)
#         d = np.maximum(0.0, e1 + (csum[taus + n_int] - csum[taus]) - 2.0 * r)

#         cmndf = np.ones_like(d)
#         idx = np.arange(1, len(d))
#         cmndf[1:] = d[1:] * idx / np.maximum(np.cumsum(d[1:]), 1e-12)

#         sub = cmndf[tau_min : tau_max + 1]
#         is_min = (sub[1:-1] <= sub[:-2]) & (sub[1:-1] < sub[2:])
#         ks = list(np.where(is_min)[0] + 1)
#         gk = int(np.argmin(sub))
#         if gk not in ks:
#             ks.append(gk)
#         ks = [int(k) for k in ks if sub[k] < 0.42]
#         if not ks:
#             return []

#         ks.sort(key=lambda k: sub[k])
#         ks = sorted(ks[:10])

#         cands: List[Tuple[float, float, float, float]] = []
#         for k in ks:
#             tau = tau_min + k
#             if 1 <= tau < len(d) - 1:
#                 s0, s1, s2 = d[tau - 1], d[tau], d[tau + 1]
#                 den = 2.0 * (s0 - 2.0 * s1 + s2)
#                 if den > 1e-12:
#                     tau_f = tau + float(np.clip((s0 - s2) / den, -0.5, 0.5))
#                 else:
#                     c0, c1, c2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
#                     cden = 2.0 * (c0 - 2.0 * c1 + c2)
#                     tau_f = tau + (float(np.clip((c0 - c2) / cden, -0.5, 0.5)) if abs(cden) > 1e-12 else 0.0)
#             else:
#                 tau_f = float(tau)
#             f0 = self.sr / max(1.0, tau_f)
#             if self.fmin_hz * 0.96 <= f0 <= self.fmax_hz * 1.04:
#                 cands.append((tau_f, f0, freq_to_midi(f0), float(cmndf[tau])))
#         return cands

#     def _select_best_candidate(
#         self,
#         cands: List[Tuple[float, float, float, float]],
#     ) -> Optional[Tuple[float, float, float, float]]:
#         if not cands:
#             return None
#         best_c: Optional[Tuple[float, float, float, float]] = None
#         best_cost = 1e9
#         for tau_f, f0, midi, cm in cands:
#             cost = cm
#             is_subharmonic_mult = False
#             is_harmonic_overtone = False

#             for t_other, _, _, cm_other in cands:
#                 if t_other < tau_f * 0.68:
#                     ratio = tau_f / t_other
#                     k_int = round(ratio)
#                     if k_int >= 2 and abs(ratio - k_int) <= 0.06 * k_int:
#                         if k_int == 2:
#                             if cm_other <= max(0.08, cm + 0.025) and not (
#                                 cm < 0.45 * cm_other and (cm_other - cm) > 0.022
#                             ):
#                                 is_subharmonic_mult = True
#                         else:
#                             if cm_other <= 0.12 or cm_other <= cm + 0.04:
#                                 is_subharmonic_mult = True
#                 elif t_other > tau_f * 1.35:
#                     ratio = t_other / tau_f
#                     k_int = round(ratio)
#                     if k_int == 2 and abs(ratio - 2.0) <= 0.08:
#                         if cm_other < 0.45 * cm and (cm - cm_other) > 0.022:
#                             is_harmonic_overtone = True

#             if is_subharmonic_mult:
#                 cost += 0.16
#             if is_harmonic_overtone:
#                 cost += 0.16

#             if self._anchor_midi is not None and self._unvoiced_run <= 12:
#                 dist = abs(midi - self._anchor_midi)
#                 if dist <= 4.0:
#                     cost += 0.002 * dist
#                 elif dist <= 9.0:
#                     cost += 0.015
#                 elif abs(dist - 12.0) < 1.3:
#                     if midi > self._anchor_midi and cm < 0.055 and not is_harmonic_overtone:
#                         cost += 0.020
#                     else:
#                         cost += 0.120
#                 else:
#                     cost += 0.030

#             if cost < best_cost:
#                 best_cost = cost
#                 best_c = (tau_f, f0, midi, cm)
#         return best_c

#     def _yin_core(self, x: np.ndarray) -> Tuple[float, float]:
#         cands = self._yin_candidates(x)
#         best = self._select_best_candidate(cands)
#         if best is None:
#             return 0.0, 0.0
#         _, f0, _, cm = best
#         if cm >= 0.30:
#             return 0.0, 0.0
#         return f0, float(np.clip(1.0 - cm, 0.0, 1.0))

#     def _estimate_vibrato(self, t: float, midi: float) -> Tuple[float, float, float]:
#         if self._vib_history and (
#             t < self._vib_history[-1][0]
#             or (t - self._vib_history[-1][0]) > 0.14
#             or abs(midi - self._vib_history[-1][1]) > 0.75
#         ):
#             self._vib_history.clear()

#         self._vib_history.append((t, midi))
#         while self._vib_history and (t - self._vib_history[0][0]) > 0.48:
#             self._vib_history.popleft()
#         if len(self._vib_history) < 20:
#             return 0.0, 0.0, midi

#         ts = np.array([v[0] for v in self._vib_history], dtype=np.float64)
#         vals = np.array([v[1] for v in self._vib_history], dtype=np.float64)
#         dur = float(ts[-1] - ts[0])
#         center = float(np.mean(vals))
#         if dur < 0.28 or np.ptp(vals) > 1.75:
#             return 0.0, 0.0, center

#         t_rel = ts - np.mean(ts)
#         denom = float(np.dot(t_rel, t_rel))
#         slope = float(np.dot(t_rel, vals - center) / denom) if denom > 1e-9 else 0.0
#         detrended = (vals - (center + slope * t_rel)) * 100.0

#         depth = float(0.5 * (np.percentile(detrended, 92) - np.percentile(detrended, 8)))
#         if depth < 10.0 or depth > 95.0:
#             return 0.0, 0.0, center
#         if np.min(detrended) > -8.0 or np.max(detrended) < 8.0:
#             return 0.0, 0.0, center

#         z_times: List[float] = []
#         for k in range(len(detrended) - 1):
#             d0, d1 = detrended[k], detrended[k + 1]
#             if (d0 < 0.0 <= d1) or (d0 >= 0.0 > d1):
#                 frac = abs(d0) / max(1e-9, abs(d0) + abs(d1))
#                 z_times.append(float(ts[k] + frac * (ts[k + 1] - ts[k])))

#         if len(z_times) < 4:
#             return 0.0, 0.0, center
#         span_z = z_times[-1] - z_times[0]
#         if span_z < 0.20:
#             return 0.0, 0.0, center

#         rate_hz = (0.5 * (len(z_times) - 1)) / span_z
#         if 3.2 <= rate_hz <= 8.5:
#             i0 = int(np.searchsorted(ts, z_times[0]))
#             i1 = int(np.searchsorted(ts, z_times[-1]))
#             cyc_center = float(np.mean(vals[i0:i1])) if (i1 - i0) >= 6 else center
#             return rate_hz, depth, cyc_center
#         return 0.0, 0.0, center

#     def _on_unvoiced(self) -> None:
#         self._voiced_state = False
#         self._unvoiced_run += 1
#         self._pending_leap = None
#         if self._unvoiced_run > 12:
#             self._anchor_midi = None
#             self._smooth_midi = 0.0
#             self._recent_midis.clear()
#             self._vib_history.clear()

#     def process_block(
#         self,
#         mic_block: np.ndarray,
#         ref_block: Optional[np.ndarray],
#         t: float,
#     ) -> PitchFrame:
#         with self._lock:
#             m_in = np.asarray(mic_block, dtype=np.float64).ravel()
#             n = len(m_in)
#             if n == 0:
#                 return self.last_frame

#             m_bp, self._mic_zi = signal.sosfilt(self._bp_sos, m_in, zi=self._mic_zi)

#             if ref_block is not None and len(ref_block) > 0:
#                 r_in = np.asarray(ref_block, dtype=np.float64).ravel()
#                 if len(r_in) != n:
#                     r_in = np.resize(r_in, n)
#                 r_bp, self._ref_zi = signal.sosfilt(self._bp_sos, r_in, zi=self._ref_zi)
#             else:
#                 r_bp = np.zeros(n, dtype=np.float64)

#             if n >= len(self._mic_ring):
#                 self._mic_ring[:] = m_bp[-len(self._mic_ring):]
#             else:
#                 self._mic_ring[:-n] = self._mic_ring[n:]
#                 self._mic_ring[-n:] = m_bp

#             if n >= len(self._ref_ring):
#                 self._ref_ring[:] = r_bp[-len(self._ref_ring):]
#             else:
#                 self._ref_ring[:-n] = self._ref_ring[n:]
#                 self._ref_ring[-n:] = r_bp

#             mic_rms = float(np.sqrt(np.mean(self._mic_ring * self._mic_ring)))
#             ref_rms_cur = float(np.sqrt(np.mean(self._ref_ring[-len(self._mic_ring):] ** 2)))
#             decay = math.exp(-n / (0.090 * self.sr))
#             self._ref_rms_env = max(ref_rms_cur, self._ref_rms_env * decay)

#             noise_gate = max(0.0032, self.noise_floor_rms * 2.2)
#             if mic_rms < noise_gate:
#                 self._on_unvoiced()
#                 pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, False, 0.0)
#                 self.last_frame = pf
#                 return pf

#             if self.speaker_safe and self._ref_rms_env > 1e-5:
#                 bleed_thresh = self.bleed_ratio * self._ref_rms_env
#                 if self.enable_echo_suppress:
#                     cleaned, rho, res_ratio = self._echo_suppress_core(self._mic_ring, self._ref_ring)
#                     clean_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
#                     if (
#                         clean_rms < noise_gate
#                         or (rho > 0.65 and res_ratio < 0.30 and clean_rms < bleed_thresh)
#                         or (clean_rms < 0.55 * bleed_thresh and mic_rms < bleed_thresh)
#                     ):
#                         self._on_unvoiced()
#                         pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True, 0.0)
#                         self.last_frame = pf
#                         return pf
#                 else:
#                     if mic_rms < bleed_thresh:
#                         self._on_unvoiced()
#                         pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True, 0.0)
#                         self.last_frame = pf
#                         return pf
#                     cleaned = self._mic_ring
#             else:
#                 cleaned = self._mic_ring

#             cands = self._yin_candidates(cleaned)
#             best = self._select_best_candidate(cands)
#             if best is None:
#                 self._on_unvoiced()
#                 pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, False, 0.0)
#                 self.last_frame = pf
#                 return pf

#             _, f0, raw_midi, cm = best
#             enter_thresh = float(np.clip(self.yin_thresh + 0.085, 0.18, 0.26))
#             hold_thresh = float(np.clip(enter_thresh + 0.08, 0.25, 0.34))
#             thresh = hold_thresh if self._voiced_state else enter_thresh
#             conf = float(np.clip(1.0 - cm, 0.0, 1.0))

#             if cm > thresh:
#                 self._on_unvoiced()
#                 pf = PitchFrame(t, False, 0.0, 0.0, conf, mic_rms, 0.0, 0.0, False, 0.0)
#                 self.last_frame = pf
#                 return pf

#             # Guard isolated 1-frame low-confidence pitch spikes without delaying clean leaps
#             if (
#                 self._voiced_state
#                 and self._anchor_midi is not None
#                 and abs(raw_midi - self._anchor_midi) > 6.5
#                 and cm > 0.10
#             ):
#                 if self._pending_leap is not None and abs(raw_midi - self._pending_leap[0]) < 1.5:
#                     self._pending_leap = None
#                 else:
#                     self._pending_leap = (raw_midi, f0)
#                     raw_midi = self._anchor_midi
#                     f0 = midi_to_freq(raw_midi)
#             else:
#                 self._pending_leap = None

#             if self._voiced_state and self._smooth_midi > 1.0 and abs(raw_midi - self._smooth_midi) < 0.30:
#                 midi_out = 0.78 * raw_midi + 0.22 * self._smooth_midi
#                 f0 = midi_to_freq(midi_out)
#             else:
#                 midi_out = raw_midi

#             self._voiced_state = True
#             self._unvoiced_run = 0
#             self._anchor_midi = midi_out
#             self._smooth_midi = midi_out
#             self._recent_midis.append(midi_out)

#             vib_hz, vib_cents, vib_center = self._estimate_vibrato(t, midi_out)
#             pf = PitchFrame(
#                 t, True, f0, midi_out, conf, mic_rms,
#                 vib_hz, vib_cents, False, vib_center,
#             )
#             self.last_frame = pf
#             return pf


# # ==============================================================================
# # 5. REAL-TIME PERFORMANCE SCORING & TELEMETRY ENGINE
# # ==============================================================================

# @dataclass
# class TrailPoint:
#     t: float
#     sung_midi: float
#     target_midi: Optional[float]
#     cents_err: float
#     tier: str
#     octave_shift: int


# @dataclass
# class FloatingFeedback:
#     t_created: float
#     text: str
#     midi: float
#     tier: str


# @dataclass
# class SectionStat:
#     sec_idx: int
#     name: str
#     frames_scored: int = 0
#     frames_hit: int = 0
#     abs_cents_sum: float = 0.0

#     @property
#     def accuracy_pct(self) -> float:
#         return 100.0 * self.frames_hit / max(1, self.frames_scored)


# class VocalPerformanceTracker:
#     def __init__(self, song: VocalSong, octave_free: bool = True) -> None:
#         self._lock = threading.RLock()
#         self.song = song
#         self.octave_free = octave_free

#         self.trail: Deque[TrailPoint] = deque(maxlen=420)
#         self.popups: Deque[FloatingFeedback] = deque(maxlen=12)

#         self.total_score: int = 0
#         self.combo: int = 0
#         self.best_combo: int = 0
#         self.frames_voiced_on_target: int = 0
#         self.frames_hit: int = 0
#         self.frames_perfect: int = 0
#         self.abs_cents_sum: float = 0.0
#         self.cent_history: Deque[float] = deque(maxlen=45)
#         self._stab_count: int = 0
#         self._stab_mean: float = 0.0
#         self._stab_m2: float = 0.0

#         self.vibrato_hits: int = 0
#         self.last_vibrato_hz: float = 0.0
#         self.last_vibrato_cents: float = 0.0
#         self._last_vib_t: float = -10.0

#         self.section_stats: List[SectionStat] = [
#             SectionStat(sec_idx=s.sec_idx, name=s.name) for s in song.sections
#         ]
#         self._last_popup_t: float = -10.0
#         self._last_eval_note_idx: int = -1
#         self._note_frames: Dict[int, Tuple[int, int]] = {}

#     def set_octave_free(self, enabled: bool) -> None:
#         with self._lock:
#             self.octave_free = bool(enabled)

#     def reset(self) -> None:
#         with self._lock:
#             self.trail.clear()
#             self.popups.clear()
#             self.total_score = 0
#             self.combo = 0
#             self.best_combo = 0
#             self.frames_voiced_on_target = 0
#             self.frames_hit = 0
#             self.frames_perfect = 0
#             self.abs_cents_sum = 0.0
#             self.cent_history.clear()
#             self._stab_count = 0
#             self._stab_mean = 0.0
#             self._stab_m2 = 0.0
#             self.vibrato_hits = 0
#             self.last_vibrato_hz = 0.0
#             self.last_vibrato_cents = 0.0
#             self._last_vib_t = -10.0
#             self.section_stats = [
#                 SectionStat(sec_idx=s.sec_idx, name=s.name) for s in self.song.sections
#             ]
#             self._last_popup_t = -10.0
#             self._last_eval_note_idx = -1
#             self._note_frames.clear()

#     def on_seek(self, t_sec: float) -> None:
#         with self._lock:
#             while self.trail and self.trail[-1].t > t_sec + 0.02:
#                 self.trail.pop()
#             kept_pops = [p for p in self.popups if p.t_created <= t_sec + 0.02]
#             self.popups.clear()
#             self.popups.extend(kept_pops)
#             self._last_popup_t = -10.0
#             self._last_eval_note_idx = -1
#             self._last_vib_t = -10.0
#             self.last_vibrato_hz = 0.0
#             self.last_vibrato_cents = 0.0

#     def on_transpose(self, delta_st: int) -> None:
#         with self._lock:
#             self._last_eval_note_idx = -1
#             if delta_st != 0 and not self.octave_free:
#                 shifted = [
#                     TrailPoint(
#                         tp.t,
#                         tp.sung_midi,
#                         (tp.target_midi + delta_st) if tp.target_midi is not None else None,
#                         tp.cents_err,
#                         tp.tier,
#                         tp.octave_shift,
#                     )
#                     for tp in self.trail
#                 ]
#                 self.trail.clear()
#                 self.trail.extend(shifted)

#     def active_note_at(self, t: float) -> Optional[VocalNote]:
#         with self._lock:
#             notes = self.song.notes
#             if not notes:
#                 return None
#             idx = bisect.bisect_right(self.song.note_t0s, t) - 1
#             if 0 <= idx < len(notes):
#                 vn = notes[idx]
#                 if vn.t0 <= t <= vn.t1:
#                     return vn
#             if idx + 1 < len(notes):
#                 nxt = notes[idx + 1]
#                 if (nxt.t0 - 0.03) <= t <= nxt.t1:
#                     return nxt
#             if 0 <= idx < len(notes):
#                 vn = notes[idx]
#                 if (vn.t0 - 0.03) <= t <= (vn.t1 + 0.04):
#                     return vn
#             return None

#     def active_bar_at(self, t: float) -> Optional[VocalBar]:
#         with self._lock:
#             if t < self.song.ci_end_s or not self.song.bars:
#                 return None
#             b_idx = max(0, min(len(self.song.bars) - 1, bisect.bisect_right(self.song.bar_t0s, t) - 1))
#             return self.song.bars[b_idx]

#     def active_slot_at(self, t: float) -> Optional[ChordSlot]:
#         with self._lock:
#             if not self.song.slots:
#                 return None
#             s_idx = max(0, min(len(self.song.slots) - 1, bisect.bisect_right(self.song.slot_t0s, t) - 1))
#             return self.song.slots[s_idx]

#     @staticmethod
#     def _expected_target_midi(vn: VocalNote, t: float) -> float:
#         if vn.slide_to_midi is not None and vn.dur_s > 0.05:
#             u = float(np.clip((t - vn.t0) / vn.dur_s, 0.0, 1.0))
#             u_sm = 0.5 * (1.0 - math.cos(math.pi * u))
#             return vn.midi + (vn.slide_to_midi - vn.midi) * u_sm
#         return vn.midi

#     @staticmethod
#     def _tier_for_cents(abs_c: float) -> Tuple[str, int]:
#         if abs_c <= 18.0:
#             return "perfect", 26
#         if abs_c <= 38.0:
#             return "great", 18
#         if abs_c <= 65.0:
#             return "close", 8
#         return "off", 0

#     def _update_vibrato_telemetry(self, pf: PitchFrame) -> None:
#         if pf.vib_hz > 0.0:
#             self.last_vibrato_hz = pf.vib_hz
#             self.last_vibrato_cents = pf.vib_cents
#             self._last_vib_t = pf.t
#         elif pf.t < self._last_vib_t or (pf.t - self._last_vib_t) > 0.25:
#             self.last_vibrato_hz = 0.0
#             self.last_vibrato_cents = 0.0

#     def evaluate_only(self, pf: PitchFrame) -> Dict[str, Any]:
#         """Evaluate pitch against target at pf.t without mutating trail or score."""
#         with self._lock:
#             t = pf.t
#             self._update_vibrato_telemetry(pf)
#             bar = self.active_bar_at(t)
#             slot = self.active_slot_at(t)
#             vn = self.active_note_at(t)

#             if not pf.voiced:
#                 return {
#                     "target_note": vn,
#                     "target_midi": self._expected_target_midi(vn, t) if vn else None,
#                     "cents_err": 0.0,
#                     "tier": "unvoiced",
#                     "effective_midi": 0.0,
#                     "raw_midi": 0.0,
#                     "octave_shift": 0,
#                     "improv_role": "",
#                 }

#             use_vib_center = (
#                 pf.vib_hz > 0.0
#                 and pf.center_midi > 1.0
#                 and abs(pf.center_midi - pf.midi) <= 0.70
#             )
#             score_midi = pf.center_midi if use_vib_center else pf.midi
#             if vn is not None:
#                 tgt_m = self._expected_target_midi(vn, t)
#                 cents_err, eff_m, oct_shift = evaluate_pitch_error(pf.midi, tgt_m, self.octave_free)
#                 score_err, _, _ = evaluate_pitch_error(score_midi, tgt_m, self.octave_free)
#                 tier, _ = self._tier_for_cents(abs(score_err))
#                 return {
#                     "target_note": vn,
#                     "target_midi": tgt_m,
#                     "cents_err": cents_err,
#                     "tier": tier,
#                     "effective_midi": eff_m,
#                     "raw_midi": pf.midi,
#                     "octave_shift": oct_shift,
#                     "improv_role": "",
#                 }

#             if bar is not None and bar.solo_mode == "improv_zone" and slot is not None:
#                 sec = self.song.sections[bar.sec_idx]
#                 cdef = self.song.chords[slot.chord_name]
#                 nearest_pc = int(round(score_midi)) % 12
#                 cents_to_semi = (pf.midi - round(pf.midi)) * 100.0
#                 abs_c = abs((score_midi - round(score_midi)) * 100.0)
#                 if nearest_pc == cdef.root_pc and abs_c <= 42.0:
#                     role_label, tier = "ROOT!", "perfect"
#                 elif nearest_pc in cdef.triad_pcs and abs_c <= 42.0:
#                     role_label, tier = "3RD / 5TH!", "perfect"
#                 elif nearest_pc in cdef.color_pcs and abs_c <= 42.0:
#                     role_label, tier = "COLOR TONE!", "great"
#                 elif nearest_pc in sec.scale_pcs and abs_c <= 42.0:
#                     role_label, tier = "IN SCALE!", "great"
#                 elif abs_c <= 65.0 and nearest_pc in sec.scale_pcs:
#                     role_label, tier = "CLOSE", "close"
#                 else:
#                     role_label, tier = "OUT OF KEY", "off"
#                 return {
#                     "target_note": None,
#                     "target_midi": float(round(pf.midi)),
#                     "cents_err": cents_to_semi,
#                     "tier": tier,
#                     "effective_midi": pf.midi,
#                     "raw_midi": pf.midi,
#                     "octave_shift": 0,
#                     "improv_role": role_label,
#                 }

#             return {
#                 "target_note": None,
#                 "target_midi": None,
#                 "cents_err": 0.0,
#                 "tier": "great",
#                 "effective_midi": pf.midi,
#                 "raw_midi": pf.midi,
#                 "octave_shift": 0,
#                 "improv_role": "",
#             }

#     def _flush_note_popup(self, t: float, cur_note_idx: int) -> None:
#         if cur_note_idx != self._last_eval_note_idx:
#             if 0 <= self._last_eval_note_idx < len(self.song.notes):
#                 prev_tot, prev_hit = self._note_frames.get(self._last_eval_note_idx, (0, 0))
#                 if prev_tot >= 4 and (prev_hit / prev_tot) >= 0.65 and (t - self._last_popup_t) > 0.42:
#                     msg = "LOCKED!" if (prev_hit / prev_tot) >= 0.85 else "GREAT!"
#                     prev_m = self.song.notes[self._last_eval_note_idx].midi
#                     self.popups.append(FloatingFeedback(t, msg, prev_m + 1.5, "perfect"))
#                     self._last_popup_t = t
#             self._last_eval_note_idx = cur_note_idx

#     def _record_stability(self, cents_err: float) -> None:
#         self.cent_history.append(cents_err)
#         self._stab_count += 1
#         delta = cents_err - self._stab_mean
#         self._stab_mean += delta / self._stab_count
#         delta2 = cents_err - self._stab_mean
#         self._stab_m2 += delta * delta2

#     def update(self, pf: PitchFrame) -> Dict[str, Any]:
#         with self._lock:
#             t = pf.t
#             if self.trail and t < self.trail[-1].t - 0.12:
#                 self.on_seek(t)

#             self._update_vibrato_telemetry(pf)
#             bar = self.active_bar_at(t)
#             slot = self.active_slot_at(t)
#             vn = self.active_note_at(t)

#             self._flush_note_popup(t, vn.note_idx if vn is not None else -1)

#             is_improv = (bar is not None and bar.solo_mode == "improv_zone" and vn is None)

#             if not pf.voiced:
#                 self.trail.append(TrailPoint(t, 0.0, vn.midi if vn else None, 0.0, "unvoiced", 0))
#                 return {
#                     "target_note": vn,
#                     "target_midi": self._expected_target_midi(vn, t) if vn else None,
#                     "cents_err": 0.0,
#                     "tier": "unvoiced",
#                     "effective_midi": 0.0,
#                     "raw_midi": 0.0,
#                     "octave_shift": 0,
#                     "improv_role": "",
#                 }

#             if pf.vib_hz > 0.0:
#                 self.vibrato_hits += 1

#             use_vib_center = (
#                 pf.vib_hz > 0.0
#                 and pf.center_midi > 1.0
#                 and abs(pf.center_midi - pf.midi) <= 0.70
#             )
#             score_midi = pf.center_midi if use_vib_center else pf.midi

#             if vn is not None:
#                 tgt_m = self._expected_target_midi(vn, t)
#                 in_onset_grace = (t - vn.t0) < 0.095 or (vn.t1 - t) < 0.035
#                 cents_err, eff_m, oct_shift = evaluate_pitch_error(pf.midi, tgt_m, self.octave_free)
#                 score_cents_err, _, _ = evaluate_pitch_error(score_midi, tgt_m, self.octave_free)
#                 abs_c = abs(score_cents_err)
#                 tier, pts = self._tier_for_cents(abs_c)

#                 self.trail.append(TrailPoint(t, eff_m, tgt_m, cents_err, tier, oct_shift))

#                 if not in_onset_grace:
#                     self.frames_voiced_on_target += 1
#                     self.abs_cents_sum += abs_c
#                     self._record_stability(score_cents_err)
#                     st = self.section_stats[vn.sec_idx]
#                     st.frames_scored += 1
#                     st.abs_cents_sum += abs_c

#                     nt_tot, nt_hit = self._note_frames.get(vn.note_idx, (0, 0))
#                     if tier in ("perfect", "great"):
#                         self.frames_hit += 1
#                         if tier == "perfect":
#                             self.frames_perfect += 1
#                         st.frames_hit += 1
#                         nt_hit += 1
#                         self.combo += 1
#                         self.best_combo = max(self.best_combo, self.combo)
#                         mult = 1 + min(4, self.combo // 15)
#                         vib_bonus = 8 if (vn.art == "vibrato" and pf.vib_hz > 0.0) else 0
#                         self.total_score += (pts + vib_bonus) * mult
#                     elif tier == "close":
#                         self.combo = max(0, self.combo)
#                         self.total_score += pts
#                     else:
#                         self.combo = 0
#                     self._note_frames[vn.note_idx] = (nt_tot + 1, nt_hit)

#                 return {
#                     "target_note": vn,
#                     "target_midi": tgt_m,
#                     "cents_err": cents_err,
#                     "tier": tier,
#                     "effective_midi": eff_m,
#                     "raw_midi": pf.midi,
#                     "octave_shift": oct_shift,
#                     "improv_role": "",
#                 }

#             if is_improv and slot is not None and bar is not None:
#                 sec = self.song.sections[bar.sec_idx]
#                 cdef = self.song.chords[slot.chord_name]
#                 nearest_pc = int(round(score_midi)) % 12
#                 cents_to_semi = (pf.midi - round(pf.midi)) * 100.0
#                 score_cents = (score_midi - round(score_midi)) * 100.0
#                 abs_c = abs(score_cents)

#                 if nearest_pc == cdef.root_pc and abs_c <= 42.0:
#                     role_label, tier = "ROOT!", "perfect"
#                 elif nearest_pc in cdef.triad_pcs and abs_c <= 42.0:
#                     role_label, tier = "3RD / 5TH!", "perfect"
#                 elif nearest_pc in cdef.color_pcs and abs_c <= 42.0:
#                     role_label, tier = "COLOR TONE!", "great"
#                 elif nearest_pc in sec.scale_pcs and abs_c <= 42.0:
#                     role_label, tier = "IN SCALE!", "great"
#                 elif abs_c <= 65.0 and nearest_pc in sec.scale_pcs:
#                     role_label, tier = "CLOSE", "close"
#                 else:
#                     role_label, tier = "OUT OF KEY", "off"

#                 self.trail.append(TrailPoint(t, pf.midi, round(pf.midi), cents_to_semi, tier, 0))
#                 self.frames_voiced_on_target += 1
#                 self.abs_cents_sum += abs_c
#                 self._record_stability(score_cents)
#                 st = self.section_stats[bar.sec_idx]
#                 st.frames_scored += 1
#                 st.abs_cents_sum += abs_c
#                 if tier in ("perfect", "great"):
#                     self.frames_hit += 1
#                     st.frames_hit += 1
#                     self.combo += 1
#                     self.best_combo = max(self.best_combo, self.combo)
#                     self.total_score += 24 if tier == "perfect" else 16
#                     if (t - self._last_popup_t) > 0.65:
#                         self.popups.append(FloatingFeedback(t, role_label, pf.midi + 1.5, tier))
#                         self._last_popup_t = t
#                 else:
#                     self.combo = 0

#                 return {
#                     "target_note": None,
#                     "target_midi": float(round(pf.midi)),
#                     "cents_err": cents_to_semi,
#                     "tier": tier,
#                     "effective_midi": pf.midi,
#                     "raw_midi": pf.midi,
#                     "octave_shift": 0,
#                     "improv_role": role_label,
#                 }

#             self.trail.append(TrailPoint(t, pf.midi, None, 0.0, "great", 0))
#             return {
#                 "target_note": None,
#                 "target_midi": None,
#                 "cents_err": 0.0,
#                 "tier": "great",
#                 "effective_midi": pf.midi,
#                 "raw_midi": pf.midi,
#                 "octave_shift": 0,
#                 "improv_role": "",
#             }

#     def summary(self) -> Dict[str, Any]:
#         with self._lock:
#             acc = 100.0 * self.frames_hit / max(1, self.frames_voiced_on_target)
#             mean_c = self.abs_cents_sum / max(1, self.frames_voiced_on_target)
#             if self._stab_count >= 5:
#                 std_c = math.sqrt(max(0.0, self._stab_m2 / self._stab_count))
#                 stab = 100.0 * max(0.0, 1.0 - std_c / 50.0)
#             else:
#                 cent_list = list(self.cent_history)
#                 stab = (
#                     100.0 * max(0.0, 1.0 - float(np.std(cent_list)) / 50.0)
#                     if len(cent_list) >= 5
#                     else 85.0
#                 )
#             if self.frames_voiced_on_target < 10:
#                 grade = "N/A"
#             elif acc >= 94.0:
#                 grade = "S+"
#             elif acc >= 88.0:
#                 grade = "S"
#             elif acc >= 78.0:
#                 grade = "A"
#             elif acc >= 66.0:
#                 grade = "B"
#             elif acc >= 52.0:
#                 grade = "C"
#             else:
#                 grade = "D"
#             return {
#                 "score": self.total_score,
#                 "accuracy_pct": acc,
#                 "mean_abs_cents": mean_c,
#                 "stability_pct": stab,
#                 "best_combo": self.best_combo,
#                 "grade": grade,
#                 "vibrato_hits": self.vibrato_hits,
#                 "sections": [
#                     {"name": st.name, "accuracy_pct": st.accuracy_pct, "scored": st.frames_scored}
#                     for st in self.section_stats
#                     if st.frames_scored > 0
#                 ],
#             }

#     def snapshot(self) -> Dict[str, Any]:
#         """Atomic thread-safe copy for UI frame rendering."""
#         with self._lock:
#             return {
#                 "trail": list(self.trail),
#                 "popups": list(self.popups),
#                 "summary": self.summary(),
#                 "total_score": self.total_score,
#                 "combo": self.combo,
#                 "last_vibrato_hz": self.last_vibrato_hz,
#                 "last_vibrato_cents": self.last_vibrato_cents,
#             }


# # ==============================================================================
# # 6. FULL-DUPLEX AUDIO SESSION
# # ==============================================================================

# class AudioSession:
#     def __init__(
#         self,
#         song: VocalSong,
#         backing_audio: np.ndarray,
#         pitch_tracker: YinPitchTracker,
#         perf_tracker: VocalPerformanceTracker,
#         *,
#         backing_gain: float = 0.55,
#         demo_mode: bool = False,
#         demo_skill: float = 0.88,
#         sr: int = SR,
#     ) -> None:
#         self.song = song
#         self.backing_audio = DSP.ensure_stereo(backing_audio)
#         self.pitch_tracker = pitch_tracker
#         self.perf_tracker = perf_tracker
#         self.backing_gain = float(np.clip(backing_gain, 0.0, 1.5))
#         self.demo_mode = demo_mode
#         self.demo_skill = float(np.clip(demo_skill, 0.2, 1.0))
#         self.sr = sr

#         self._lock = threading.Lock()
#         self._acc_lock = threading.Lock()
#         self._cal_lock = threading.Lock()
#         self._eval_lock = threading.Lock()
#         self.play_idx: int = 0
#         self.paused: bool = False
#         self.finished: bool = False
#         self.loop_range: Optional[Tuple[int, int]] = None

#         self._preview_buf: Optional[np.ndarray] = None
#         self._preview_idx: int = 0
#         self._preview_active: bool = False

#         self._stream: Any = None
#         self._out_stream: Any = None
#         self._in_stream: Any = None
#         self._sim_thread: Optional[threading.Thread] = None
#         self._running: bool = False
#         self.backend_name: str = "Simulated Demo"
#         self.last_eval: Dict[str, Any] = {
#             "target_note": None, "target_midi": None, "cents_err": 0.0,
#             "tier": "unvoiced", "effective_midi": 0.0, "raw_midi": 0.0,
#             "octave_shift": 0, "improv_role": "",
#         }

#         self._mic_acc = np.zeros(0, dtype=np.float32)
#         self._ref_acc = np.zeros(0, dtype=np.float32)
#         self._acc_start_idx: int = 0
#         self._cal_active: bool = False
#         self._cal_mode: str = ""
#         self._cal_mic_samples: List[np.ndarray] = []
#         self._cal_ref_samples: List[np.ndarray] = []

#         self._split_ref_buf = np.zeros(0, dtype=np.float32)
#         self._split_ref_idx: int = 0
#         self._rng = np.random.default_rng(77)
#         self._demo_phase: float = 0.0

#     @property
#     def current_time_s(self) -> float:
#         with self._lock:
#             return self.play_idx / float(self.sr)

#     def get_last_eval(self) -> Dict[str, Any]:
#         with self._eval_lock:
#             return dict(self.last_eval)

#     def _clear_audio_accumulators(self, idx_hint: int = 0) -> None:
#         with self._acc_lock:
#             self._mic_acc = np.zeros(0, dtype=np.float32)
#             self._ref_acc = np.zeros(0, dtype=np.float32)
#             self._acc_start_idx = int(idx_hint)

#     def set_backing_audio(self, new_song: VocalSong, new_audio: np.ndarray, reset_pos: bool = False) -> None:
#         with self._lock:
#             self.song = new_song
#             self.backing_audio = DSP.ensure_stereo(new_audio)
#             self._split_ref_buf = np.zeros(0, dtype=np.float32)
#             if reset_pos:
#                 self.play_idx = 0
#                 self.finished = False
#                 self.loop_range = None
#                 self._split_ref_idx = 0
#                 with self.perf_tracker._lock:
#                     self.perf_tracker.song = new_song
#                     self.perf_tracker.reset()
#                 self.pitch_tracker.reset_buffers()
#                 self._clear_audio_accumulators(0)
#             else:
#                 self.play_idx = min(self.play_idx, max(0, len(self.backing_audio) - 1))
#                 self._split_ref_idx = self.play_idx
#                 with self.perf_tracker._lock:
#                     self.perf_tracker.song = new_song
#                 self._clear_audio_accumulators(self.play_idx)

#     def seek(self, t_sec: float) -> None:
#         with self._lock:
#             self.play_idx = int(np.clip(round(t_sec * self.sr), 0, max(0, len(self.backing_audio) - 1)))
#             self.finished = False
#             self._split_ref_buf = np.zeros(0, dtype=np.float32)
#             self._split_ref_idx = self.play_idx
#             new_t = self.play_idx / float(self.sr)
#             self.pitch_tracker.reset_buffers()
#             self.perf_tracker.on_seek(new_t)
#             self._clear_audio_accumulators(self.play_idx)

#     def toggle_pause(self) -> bool:
#         with self._lock:
#             self.paused = not self.paused
#             return self.paused

#     def play_preview(self, preview_audio: np.ndarray) -> None:
#         with self._lock:
#             self._preview_buf = DSP.ensure_stereo(preview_audio)
#             self._preview_idx = 0
#             self._preview_active = True

#     def _enqueue_split_ref(self, ref_mono: np.ndarray, idx0: int) -> None:
#         with self._lock:
#             if len(self._split_ref_buf) == 0:
#                 self._split_ref_idx = idx0
#             self._split_ref_buf = np.concatenate((self._split_ref_buf, ref_mono))
#             max_keep = max(4096, self.sr // 2)
#             if len(self._split_ref_buf) > max_keep:
#                 drop = len(self._split_ref_buf) - max_keep
#                 self._split_ref_buf = self._split_ref_buf[drop:]
#                 self._split_ref_idx += drop

#     def _dequeue_split_ref(self, frames: int) -> Tuple[np.ndarray, int]:
#         with self._lock:
#             avail = len(self._split_ref_buf)
#             if avail >= frames:
#                 r_buf = self._split_ref_buf[:frames]
#                 r_idx = self._split_ref_idx
#                 self._split_ref_buf = self._split_ref_buf[frames:]
#                 self._split_ref_idx += frames
#                 return r_buf, r_idx
#             if avail > 0:
#                 r_buf = np.concatenate((self._split_ref_buf, np.zeros(frames - avail, dtype=np.float32)))
#                 r_idx = self._split_ref_idx
#                 self._split_ref_buf = np.zeros(0, dtype=np.float32)
#                 self._split_ref_idx += avail
#                 return r_buf, r_idx
#             return np.zeros(frames, dtype=np.float32), self.play_idx

#     def _pull_output_block(self, frames: int) -> Tuple[np.ndarray, int]:
#         with self._lock:
#             cur_idx = self.play_idx
#             out = np.zeros((frames, 2), dtype=np.float32)
#             if self._preview_buf is not None:
#                 self._preview_active = True
#                 rem_p = len(self._preview_buf) - self._preview_idx
#                 take_p = min(frames, rem_p)
#                 if take_p > 0:
#                     out[:take_p] += self._preview_buf[self._preview_idx : self._preview_idx + take_p]
#                     self._preview_idx += take_p
#                 if self._preview_idx >= len(self._preview_buf):
#                     self._preview_buf = None
#                     self._preview_idx = 0
#                 return out, cur_idx

#             self._preview_active = False
#             if self.paused or self.finished:
#                 return out, cur_idx

#             n_tot = len(self.backing_audio)
#             if self.loop_range is not None:
#                 l0, l1 = self.loop_range
#                 l0 = max(0, min(l0, max(0, n_tot - 1)))
#                 l1 = max(l0 + 1, min(l1, n_tot))
#                 pos = cur_idx
#                 if pos < l0 or pos >= l1:
#                     pos = l0
#                 filled = 0
#                 while filled < frames:
#                     take = min(frames - filled, l1 - pos)
#                     if take <= 0:
#                         pos = l0
#                         continue
#                     out[filled : filled + take] = self.backing_audio[pos : pos + take] * self.backing_gain
#                     filled += take
#                     pos += take
#                     if pos >= l1:
#                         pos = l0
#                 self.play_idx = pos
#                 return out, cur_idx

#             rem = n_tot - cur_idx
#             take = min(frames, max(0, rem))
#             if take > 0:
#                 out[:take] = self.backing_audio[cur_idx : cur_idx + take] * self.backing_gain
#             self.play_idx = cur_idx + take
#             if self.play_idx >= n_tot:
#                 self.finished = True
#             return out, cur_idx

#     def _push_mic_and_ref(self, mic_mono: np.ndarray, ref_mono: np.ndarray, block_start_idx: int) -> None:
#         if len(ref_mono) != len(mic_mono):
#             ref_mono = np.resize(ref_mono, len(mic_mono)).astype(np.float32, copy=False)

#         with self._cal_lock:
#             if self._cal_active:
#                 self._cal_mic_samples.append(mic_mono.copy())
#                 self._cal_ref_samples.append(ref_mono.copy())

#         hop = self.pitch_tracker.hop_size
#         # Latest-anchored YIN center is ~520 samples (~11.8 ms) behind end of latest hop
#         center_lag = min(520, self.pitch_tracker.win_size // 2)

#         with self._acc_lock:
#             if len(self._mic_acc) == 0:
#                 self._acc_start_idx = int(block_start_idx)
#             self._mic_acc = np.concatenate((self._mic_acc, mic_mono))
#             self._ref_acc = np.concatenate((self._ref_acc, ref_mono))

#             while len(self._mic_acc) >= hop:
#                 m_hop = self._mic_acc[:hop]
#                 r_hop = self._ref_acc[:hop]
#                 self._mic_acc = self._mic_acc[hop:]
#                 self._ref_acc = self._ref_acc[hop:]
#                 hop_end_idx = self._acc_start_idx + hop
#                 self._acc_start_idx += hop
#                 t_cur = max(0.0, (hop_end_idx - center_lag) / float(self.sr))

#                 pf = self.pitch_tracker.process_block(m_hop, r_hop, t_cur)
#                 if not self.paused and not self.finished and not self._preview_active:
#                     ev = self.perf_tracker.update(pf)
#                 else:
#                     ev = self.perf_tracker.evaluate_only(pf)
#                 with self._eval_lock:
#                     self.last_eval = ev

#     def _synthesize_demo_mic(self, ref_mono: np.ndarray, start_idx: int, frames: int) -> np.ndarray:
#         delay = int(0.011 * self.sr)
#         bleed = np.zeros(frames, dtype=np.float32)
#         if delay < frames:
#             bleed[delay:] = 0.15 * ref_mono[:-delay]
#         t_vec = (start_idx + np.arange(frames, dtype=np.float64)) / float(self.sr)
#         t_mid = float(t_vec[frames // 2])
#         voice = np.zeros(frames, dtype=np.float64)

#         vn = self.perf_tracker.active_note_at(t_mid)
#         bar = self.perf_tracker.active_bar_at(t_mid)
#         slot = self.perf_tracker.active_slot_at(t_mid)

#         tgt_m: Optional[float] = None
#         if self._cal_active and self._cal_mode == "voice":
#             tgt_m = 60.0
#         elif self._cal_active and self._cal_mode in ("noise", "bleed"):
#             tgt_m = None
#         elif vn is not None:
#             tgt_m = self.perf_tracker._expected_target_midi(vn, t_mid)
#         elif bar is not None and bar.solo_mode == "improv_zone" and slot is not None:
#             cdef = self.song.chords[slot.chord_name]
#             step = int((t_mid - bar.t0) / max(0.1, self.song.spb * 0.75))
#             pc = cdef.triad_pcs[step % len(cdef.triad_pcs)]
#             tgt_m = 60.0 + float(pc)

#         if tgt_m is not None and (not self.paused or self._cal_mode == "voice") and not self.finished:
#             drift_cents = (1.0 - self.demo_skill) * 38.0 * np.sin(2.0 * np.pi * 0.9 * t_vec)
#             vib_c = 22.0 * np.sin(2.0 * np.pi * 5.4 * t_vec) if (vn is None or vn.dur_s > 0.45) else 0.0
#             f0_vec = 440.0 * (2.0 ** ((tgt_m + (drift_cents + vib_c) / 100.0 - 69.0) / 12.0))
#             ph = self._demo_phase + 2.0 * np.pi * np.cumsum(f0_vec) / float(self.sr)
#             self._demo_phase = float(ph[-1] % (2.0 * np.pi))
#             voice = 0.085 * (0.45 * np.sin(ph) + 0.40 * np.sin(2.0 * ph + 0.4) + 0.25 * np.sin(3.0 * ph + 0.9))

#         noise = 0.0018 * self._rng.standard_normal(frames)
#         return (bleed + voice + noise).astype(np.float32)

#     def _sim_loop(self) -> None:
#         block = 512
#         next_t = time.perf_counter()
#         while self._running:
#             out, cur_idx = self._pull_output_block(block)
#             ref_mono = 0.5 * (out[:, 0] + out[:, 1])
#             mic_sim = self._synthesize_demo_mic(ref_mono, cur_idx, block)
#             self._push_mic_and_ref(mic_sim, ref_mono, cur_idx)
#             next_t += block / float(self.sr)
#             slp = next_t - time.perf_counter()
#             if slp > 0:
#                 time.sleep(slp)
#             else:
#                 next_t = time.perf_counter()

#     def start(self) -> str:
#         if self._running:
#             return self.backend_name
#         self._running = True
#         with self._lock:
#             self._split_ref_buf = np.zeros(0, dtype=np.float32)
#             self._split_ref_idx = self.play_idx

#         if self.demo_mode:
#             self.backend_name = "Simulated Demo Singer"
#             self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
#             self._sim_thread.start()
#             return self.backend_name

#         try:
#             import sounddevice as sd  # type: ignore

#             def _duplex_cb(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
#                 blk, idx0 = self._pull_output_block(frames)
#                 outdata[:] = blk
#                 ref_mono = 0.5 * (blk[:, 0] + blk[:, 1])
#                 mic_mono = indata[:, 0].astype(np.float32, copy=False)
#                 self._push_mic_and_ref(mic_mono, ref_mono, idx0)

#             try:
#                 self._stream = sd.Stream(
#                     samplerate=self.sr, blocksize=512, channels=(1, 2), dtype="float32",
#                     latency="low", callback=_duplex_cb,
#                 )
#                 self._stream.start()
#                 self.backend_name = "sounddevice (Full-Duplex)"
#                 return self.backend_name
#             except Exception:
#                 def _out_cb(outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
#                     blk, idx0 = self._pull_output_block(frames)
#                     outdata[:] = blk
#                     r_m = 0.5 * (blk[:, 0] + blk[:, 1])
#                     self._enqueue_split_ref(r_m, idx0)

#                 def _in_cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
#                     mic_mono = indata[:, 0].astype(np.float32, copy=False)
#                     r_buf, r_idx = self._dequeue_split_ref(len(mic_mono))
#                     self._push_mic_and_ref(mic_mono, r_buf, r_idx)

#                 self._out_stream = sd.OutputStream(samplerate=self.sr, blocksize=512, channels=2, dtype="float32", callback=_out_cb)
#                 self._in_stream = sd.InputStream(samplerate=self.sr, blocksize=512, channels=1, dtype="float32", callback=_in_cb)
#                 self._out_stream.start()
#                 self._in_stream.start()
#                 self.backend_name = "sounddevice (Split I/O)"
#                 return self.backend_name
#         except Exception:
#             pass

#         try:
#             import pyaudio  # type: ignore

#             pa = pyaudio.PyAudio()

#             def _pa_out_cb(in_data: Any, frame_count: int, time_info: Any, status: Any) -> Tuple[bytes, int]:
#                 blk, idx0 = self._pull_output_block(frame_count)
#                 r_m = 0.5 * (blk[:, 0] + blk[:, 1])
#                 self._enqueue_split_ref(r_m, idx0)
#                 return blk.tobytes(), pyaudio.paContinue

#             def _pa_in_cb(in_data: bytes, frame_count: int, time_info: Any, status: Any) -> Tuple[None, int]:
#                 mic = np.frombuffer(in_data, dtype=np.float32)
#                 r_buf, r_idx = self._dequeue_split_ref(len(mic))
#                 self._push_mic_and_ref(mic, r_buf, r_idx)
#                 return None, pyaudio.paContinue

#             self._out_stream = pa.open(format=pyaudio.paFloat32, channels=2, rate=self.sr, output=True, frames_per_buffer=512, stream_callback=_pa_out_cb)
#             self._in_stream = pa.open(format=pyaudio.paFloat32, channels=1, rate=self.sr, input=True, frames_per_buffer=512, stream_callback=_pa_in_cb)
#             self._stream = pa
#             self._out_stream.start_stream()
#             self._in_stream.start_stream()
#             self.backend_name = "PyAudio (Split I/O)"
#             return self.backend_name
#         except Exception:
#             pass

#         self.demo_mode = True
#         self.backend_name = "Simulated Demo (No Audio Device)"
#         self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
#         self._sim_thread.start()
#         return self.backend_name

#     def stop(self) -> None:
#         self._running = False
#         if self._sim_thread is not None:
#             self._sim_thread.join(timeout=0.6)
#             self._sim_thread = None
#         for strm in (self._stream, self._out_stream, self._in_stream):
#             if strm is None:
#                 continue
#             try:
#                 if hasattr(strm, "stop"):
#                     strm.stop()
#                 if hasattr(strm, "stop_stream"):
#                     strm.stop_stream()
#                 if hasattr(strm, "close"):
#                     strm.close()
#                 if hasattr(strm, "terminate"):
#                     strm.terminate()
#             except Exception:
#                 pass
#         self._stream = None
#         self._out_stream = None
#         self._in_stream = None

#     def run_calibration_step(self, mode: str, duration_s: float = 1.2) -> Dict[str, Any]:
#         with self._cal_lock:
#             self._cal_mic_samples = []
#             self._cal_ref_samples = []
#             self._cal_mode = mode
#             self._cal_active = True

#         if mode == "bleed":
#             start_samp = min(
#                 max(0, len(self.backing_audio) - int(duration_s * self.sr)),
#                 int(self.song.ci_end_s * self.sr),
#             )
#             end_samp = min(len(self.backing_audio), start_samp + int(duration_s * self.sr))
#             pulse = self.backing_audio[start_samp:end_samp]
#             if len(pulse) < int(0.4 * self.sr):
#                 pulse = np.zeros((int(duration_s * self.sr), 2), dtype=np.float32)
#             self.play_preview(pulse * self.backing_gain)

#         time.sleep(duration_s)
#         with self._cal_lock:
#             self._cal_active = False
#             self._cal_mode = ""
#             mic_list = list(self._cal_mic_samples)
#             ref_list = list(self._cal_ref_samples)

#         if not mic_list:
#             return {"ok": False, "reason": "No mic samples received"}

#         mic_arr = np.concatenate(mic_list).astype(np.float64)
#         ref_arr = np.concatenate(ref_list).astype(np.float64)

#         # Skip initial 150ms so keyboard SPACE/ENTER click never skews calibration
#         trim = int(0.15 * self.sr)
#         if len(mic_arr) > trim + int(0.35 * self.sr):
#             mic_eval = mic_arr[trim:]
#             ref_eval = ref_arr[trim:] if len(ref_arr) == len(mic_arr) else ref_arr
#         else:
#             mic_eval = mic_arr
#             ref_eval = ref_arr

#         sos = self.pitch_tracker._bp_sos
#         mic_bp = signal.sosfilt(sos, mic_eval)
#         ref_bp = signal.sosfilt(sos, ref_eval)
#         mic_rms = float(np.sqrt(np.mean(mic_bp * mic_bp)))
#         ref_rms = float(np.sqrt(np.mean(ref_bp * ref_bp)))

#         if mode == "noise":
#             with self.pitch_tracker._lock:
#                 self.pitch_tracker.noise_floor_rms = float(np.clip(mic_rms, 0.0012, 0.04))
#                 nf = self.pitch_tracker.noise_floor_rms
#             return {"ok": True, "noise_floor_rms": nf}

#         if mode == "bleed":
#             if ref_rms > 1e-4:
#                 raw_ratio = mic_rms / ref_rms
#                 win = self.pitch_tracker.win_size
#                 post_energies: List[float] = []
#                 ref_hist = np.zeros(8192, dtype=np.float64)
#                 for i in range(0, len(mic_bp) - win, 512):
#                     m_w = mic_bp[i : i + win]
#                     r_end = min(len(ref_bp), i + win)
#                     r_start = max(0, r_end - 8192)
#                     seg = ref_bp[r_start:r_end]
#                     if len(seg) < 8192:
#                         ref_hist[:-len(seg)] = 0.0
#                         ref_hist[-len(seg):] = seg
#                     else:
#                         ref_hist[:] = seg
#                     cleaned, _, _ = YinPitchTracker._echo_suppress_core(m_w, ref_hist)
#                     post_energies.append(float(np.mean(cleaned * cleaned)))
#                 post_rms = math.sqrt(float(np.mean(post_energies))) if post_energies else mic_rms
#                 post_ratio = post_rms / ref_rms
#                 measured_ratio = max(post_ratio * 2.2, raw_ratio * 0.70)
#             else:
#                 measured_ratio = 0.85

#             with self.pitch_tracker._lock:
#                 self.pitch_tracker.bleed_ratio = float(np.clip(measured_ratio, 0.28, 4.5))
#                 br = self.pitch_tracker.bleed_ratio
#             return {
#                 "ok": True,
#                 "bleed_ratio": br,
#                 "mic_bp_rms": mic_rms,
#                 "ref_bp_rms": ref_rms,
#             }

#         if mode == "voice":
#             hop = 512
#             win = 2048
#             midis: List[float] = []
#             tmp_tr = YinPitchTracker(self.sr, win, hop, 72.0, 1200.0)
#             tmp_tr.set_speaker_safe(False)
#             tmp_tr.noise_floor_rms = self.pitch_tracker.noise_floor_rms
#             for i in range(0, len(mic_eval) - hop, hop):
#                 pf = tmp_tr.process_block(mic_eval[i : i + hop], None, i / float(self.sr))
#                 if pf.voiced and pf.conf > 0.75:
#                     midis.append(pf.midi)
#             if len(midis) < 4:
#                 return {"ok": False, "reason": "Keep singing steadily for 1.5s"}
#             med = float(np.median(midis))
#             rec = recommend_range_for_midi(med)
#             return {
#                 "ok": True,
#                 "center_midi": med,
#                 "center_note": midi_to_name(med),
#                 "recommended_range": rec,
#             }

#         return {"ok": False, "reason": f"Unknown calibration mode: {mode}"}


# # ==============================================================================
# # 7. SELF-TEST
# # ==============================================================================

# def _build_selftest_song_dict() -> Dict[str, Any]:
#     return {
#         "schema": "vocal_trainer_v1",
#         "meta": {
#             "title": "Self-Test Etude",
#             "artist": "Studio Test",
#             "genre": "Warmup",
#             "difficulty": 1,
#             "bpm": 100.0,
#             "time_sig": [4, 4],
#             "key": "C Major",
#             "prefer_flats": False,
#             "count_in_beats": 4,
#             "tail_s": 1.0,
#             "description": "Built-in verification chart.",
#         },
#         "chords": {
#             "C": {"root_pc": 0, "triad_pcs": [0, 4, 7], "color_pcs": [11], "bass_root": "C2", "voicing": []},
#             "G": {"root_pc": 7, "triad_pcs": [7, 11, 2], "color_pcs": [5], "bass_root": "G2", "voicing": []},
#         },
#         "scales": {
#             "C_maj": {"name": "C Major", "pcs": [0, 2, 4, 5, 7, 9, 11], "prefer_flats": False},
#         },
#         "audio_config": {},
#         "drum_grooves": {
#             "pulse": {
#                 "crash_on_start": False,
#                 "hits": [
#                     {"beat": 0.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
#                     {"beat": 1.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
#                     {"beat": 2.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
#                     {"beat": 3.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
#                 ],
#             }
#         },
#         "bass_patterns": {
#             "root_fifth": [
#                 {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
#                 {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.75},
#             ]
#         },
#         "sections": [
#             {
#                 "id": 1,
#                 "name": "Warmup",
#                 "subtitle": "C Major Triad",
#                 "kind": "warmup",
#                 "color_hex": "#38C2F8",
#                 "scale": "C_maj",
#                 "drum_groove": "pulse",
#                 "bass_pattern": "root_fifth",
#                 "dyn": 0.85,
#                 "tip": "Relax your jaw and support from the diaphragm.",
#                 "bars": [
#                     {
#                         "chords": [{"beat": 0.0, "dur": 4.0, "chord": "C"}],
#                         "lyric_line": "Do Re Mi Sol",
#                         "lyric_next": "La Sol Fa Mi",
#                         "notes": [
#                             {"beat": 0.0, "dur": 1.0, "note": "C4", "syllable": "Do"},
#                             {"beat": 1.0, "dur": 1.0, "note": "D4", "syllable": "Re"},
#                             {"beat": 2.0, "dur": 1.0, "note": "E4", "syllable": "Mi"},
#                             {"beat": 3.0, "dur": 1.0, "note": "G4", "syllable": "Sol", "art": "vibrato"},
#                         ],
#                     },
#                     {
#                         "chords": [{"beat": 0.0, "dur": 4.0, "chord": "G"}],
#                         "lyric_line": "Freestyle Solo",
#                         "lyric_next": "",
#                         "solo_mode": "improv_zone",
#                         "notes": [],
#                     },
#                 ],
#             }
#         ],
#     }


# def run_self_test() -> bool:
#     t0 = time.time()
#     print("=== VOCAL_TRAINER_LIB SELF-TEST ===")

#     sample_path = os.path.join("songs", "01_vocal_warmup_and_solo.json")
#     tmp_path: Optional[str] = None
#     if not os.path.exists(sample_path):
#         fd, tmp_path = tempfile.mkstemp(suffix=".json")
#         with os.fdopen(fd, "w", encoding="utf-8") as fh:
#             json.dump(_build_selftest_song_dict(), fh)
#         sample_path = tmp_path

#     try:
#         song = VocalSongCompiler.compile(sample_path)
#         shift = compute_auto_transpose(song, VOCAL_RANGES["baritone"])
#         song_t = VocalSongCompiler.compile(sample_path, transpose_st=shift)
#         assert len(song.notes) >= 4 and len(song_t.notes) == len(song.notes)
#         print(f"  [1/4] Song Compilation & Auto-Transpose: PASSED ({song.title}, {len(song.notes)} notes, shift={shift:+d}st)")

#         renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES["auto"], speaker_safe=True)
#         audio, spec = renderer.render_backing()
#         assert audio.ndim == 2 and audio.shape[1] == 2
#         assert spec.ndim == 2 and spec.shape[1] == 16
#         assert float(np.max(np.abs(audio))) <= 1.0
#         print(f"  [2/4] Speaker-Safe Backing Synthesis: PASSED (shape={audio.shape}, spec={spec.shape})")

#         tr = YinPitchTracker(SR, 2048, 512, 75.0, 1120.0)
#         tt = np.arange(8192, dtype=np.float64) / SR
#         a4_sig = 0.09 * (0.6 * np.sin(2.0 * np.pi * 440.0 * tt) + 0.3 * np.sin(4.0 * np.pi * 440.0 * tt))
#         pf_last = None
#         for i in range(0, len(a4_sig), 512):
#             pf_last = tr.process_block(a4_sig[i : i + 512], np.zeros(512), i / SR)
#         assert pf_last is not None and pf_last.voiced
#         cents_a4 = abs((pf_last.midi - 69.0) * 100.0)
#         assert cents_a4 < 4.0, f"A4 error too large: {cents_a4:.2f}c"

#         tr.reset_buffers()
#         bleed_start = min(len(audio) - 8192, int(song.ci_end_s * SR) + 2048)
#         ref_slice = 0.5 * (audio[bleed_start : bleed_start + 8192, 0] + audio[bleed_start : bleed_start + 8192, 1]) * 0.55
#         false_voiced = 0
#         for i in range(0, len(ref_slice), 512):
#             r_blk = ref_slice[i : i + 512]
#             m_blk = 0.25 * r_blk
#             pf_b = tr.process_block(m_blk, r_blk, i / SR)
#             if pf_b.voiced:
#                 false_voiced += 1
#         assert false_voiced == 0, f"Speaker bleed false triggers: {false_voiced}"
#         print(f"  [3/4] YinPitchTracker & Bleed Rejection: PASSED (A4 err={cents_a4:.2f}c, false_bleed=0)")

#         tr.reset_buffers()
#         perf = VocalPerformanceTracker(song, octave_free=True)
#         sess = AudioSession(song, audio, tr, perf, backing_gain=0.55, demo_mode=True, demo_skill=0.92)
#         n_blocks = int(min(len(audio) - 512, int((song.ci_end_s + 6.0) * SR)) // 512)
#         for _ in range(n_blocks):
#             out_blk, idx0 = sess._pull_output_block(512)
#             ref_m = 0.5 * (out_blk[:, 0] + out_blk[:, 1])
#             mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
#             sess._push_mic_and_ref(mic_s, ref_m, idx0)
#         snap = perf.snapshot()
#         summ = snap["summary"]
#         assert len(snap["trail"]) > 0
#         assert summ["accuracy_pct"] > 75.0 and summ["score"] > 500, f"Unexpected summary: {summ}"
#         print(f"  [4/4] Simulated Singing & Scoring: PASSED (Score={summ['score']}, Acc={summ['accuracy_pct']:.1f}%, Grade={summ['grade']})")

#         print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
#         return True
#     finally:
#         if tmp_path is not None and os.path.exists(tmp_path):
#             try:
#                 os.remove(tmp_path)
#             except OSError:
#                 pass


# if __name__ == "__main__":
#     run_self_test()



#!/usr/bin/env python3
"""
VOCAL_TRAINER_LIB.PY — Standalone Vocal Training, Microphone DSP & Scoring Library
====================================================================================
Pure audio/DSP/musicology engine (zero OpenCV/GUI dependencies) designed to run
real-time singing & vocal-solo training games over a subtle, register-isolated
backing track synthesized on the fly with synth.py primitives.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import signal

# Automatically discover synth.py in current or parent folders
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.isfile(os.path.join(_cand, "synth.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
        break

from synth import (
    AmpConfig,
    AmpRig,
    AudioMixer,
    DSP,
    DrumEngine,
    DrumHit,
    DrumKitSpec,
    EQBand,
    FDNReverb,
    GuitarSpec,
    NoteEvent,
    ParametricEQ,
    PhysicalGuitarEngine,
    PianoEngine,
    PianoSpec,
    TUNINGS,
    Theory,
)

SR = 44100
NOTE_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


# ==============================================================================
# 1. VOCAL RANGE PROFILES & MUSIC THEORY HELPERS
# ==============================================================================

@dataclass(frozen=True)
class VocalRangeProfile:
    key: str
    label: str
    min_midi: int
    max_midi: int
    octave_free: bool
    fmin_hz: float
    fmax_hz: float


VOCAL_RANGES: Dict[str, VocalRangeProfile] = {
    "auto":     VocalRangeProfile("auto",     "Auto (Any Range)", 48, 79, True,  75.0,  1120.0),
    "bass":     VocalRangeProfile("bass",     "Bass (E2-E4)",     40, 64, False, 72.0,  430.0),
    "baritone": VocalRangeProfile("baritone", "Baritone (G2-G4)", 43, 67, False, 82.0,  510.0),
    "tenor":    VocalRangeProfile("tenor",    "Tenor (C3-C5)",    48, 72, False, 108.0, 660.0),
    "alto":     VocalRangeProfile("alto",     "Alto (F3-F5)",     53, 77, False, 145.0, 840.0),
    "mezzo":    VocalRangeProfile("mezzo",    "Mezzo (A3-A5)",    57, 81, False, 185.0, 1020.0),
    "soprano":  VocalRangeProfile("soprano",  "Soprano (C4-C6)",  60, 84, False, 215.0, 1220.0),
}
RANGE_ORDER: Tuple[str, ...] = ("auto", "bass", "baritone", "tenor", "alto", "mezzo", "soprano")


def pc_name(pc: int, prefer_flats: bool = False) -> str:
    return (NOTE_FLAT if prefer_flats else NOTE_SHARP)[int(pc) % 12]


def midi_to_name(midi: Union[int, float], prefer_flats: bool = False) -> str:
    m_int = int(round(float(midi)))
    octv = (m_int // 12) - 1
    return f"{pc_name(m_int % 12, prefer_flats)}{octv}"


def freq_to_midi(hz: float) -> float:
    if hz <= 1.0:
        return 0.0
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def evaluate_pitch_error(
    sung_midi: float,
    target_midi: float,
    octave_free: bool = True,
) -> Tuple[float, float, int]:
    """
    Compare sung MIDI vs target MIDI.
    Returns (cents_error, folded_sung_midi, octave_shift_applied).
    """
    if octave_free:
        oct_shift = int(round((target_midi - sung_midi) / 12.0))
        eff_midi = sung_midi + 12.0 * oct_shift
    else:
        oct_shift = 0
        eff_midi = sung_midi
    cents_err = (eff_midi - target_midi) * 100.0
    return cents_err, eff_midi, oct_shift


def recommend_range_for_midi(center_midi: float) -> str:
    if center_midi < 51.0:
        return "bass"
    if center_midi < 56.0:
        return "baritone"
    if center_midi < 61.5:
        return "tenor"
    if center_midi < 66.5:
        return "alto"
    if center_midi < 71.0:
        return "mezzo"
    return "soprano"


def classify_register(midi: float, profile: VocalRangeProfile) -> str:
    if midi <= 1.0:
        return ""
    span = max(12.0, float(profile.max_midi - profile.min_midi))
    rel = (midi - profile.min_midi) / span
    if rel < 0.42:
        return "CHEST"
    if rel < 0.78:
        return "MIX"
    return "HEAD"


# ==============================================================================
# 2. SONG DATA MODEL & COMPILER
# ==============================================================================

@dataclass(frozen=True)
class ChordDef:
    name: str
    root_pc: int
    triad_pcs: Tuple[int, ...]
    color_pcs: Tuple[int, ...]
    bass_root: str
    voicing: Tuple[int, ...]


@dataclass(frozen=True)
class ChordSlot:
    slot_idx: int
    bar_idx: int
    sec_idx: int
    t0: float
    t1: float
    beat0: float
    dur_beats: float
    chord_name: str


@dataclass
class VocalNote:
    note_idx: int
    bar_idx: int
    sec_idx: int
    t0: float
    t1: float
    dur_s: float
    beat0: float
    dur_beats: float
    midi: float
    label: str
    syllable: str
    word_end: bool = True
    art: str = "normal"
    slide_to_midi: Optional[float] = None
    vib_depth_cents: float = 28.0
    is_solo_riff: bool = False


@dataclass(frozen=True)
class VocalBar:
    bar_idx: int
    bar_num: int
    sec_idx: int
    t0: float
    t1: float
    chords: List[ChordSlot]
    notes: List[VocalNote]
    lyric_line: str
    lyric_next: str
    solo_mode: Optional[str]
    is_final_hit: bool
    is_final_sustain: bool
    raw_dict: Dict[str, Any]


@dataclass(frozen=True)
class VocalSection:
    sec_idx: int
    id: int
    name: str
    subtitle: str
    kind: str
    color_hex: str
    scale_name: str
    scale_pcs: Tuple[int, ...]
    prefer_flats: bool
    drum_groove: str
    bass_pattern: str
    dyn: float
    tip: str
    t0: float
    t1: float
    bar_start_idx: int
    bar_end_idx: int


@dataclass
class VocalSong:
    raw: Dict[str, Any]
    source_path: str
    title: str
    artist: str
    genre: str
    difficulty: int
    description: str
    bpm: float
    spb: float
    beats_per_bar: int
    time_sig_den: int
    count_in_beats: int
    key_label: str
    prefer_flats: bool
    transpose_st: int
    tempo_scale: float
    chords: Dict[str, ChordDef]
    sections: List[VocalSection]
    bars: List[VocalBar]
    slots: List[ChordSlot]
    notes: List[VocalNote]
    note_t0s: List[float]
    slot_t0s: List[float]
    bar_t0s: List[float]
    ci_end_s: float
    total_dur_s: float
    vocal_min_midi: float
    vocal_max_midi: float
    has_vocal_solo: bool


class VocalSongCompiler:
    @staticmethod
    def _adapt_jam_backing(raw: Dict[str, Any]) -> Dict[str, Any]:
        meta = raw["meta"]
        open_midis = [int(round(Theory.note_to_midi(n))) for n in meta["tuning_notes"]]
        out_chords: Dict[str, Any] = {}
        for cname, cd in raw["chords"].items():
            out_chords[cname] = {
                "root_pc": int(cd["root_pc"]) % 12,
                "triad_pcs": [int(x) % 12 for x in cd["triad_pcs"]],
                "color_pcs": [int(x) % 12 for x in cd.get("color_pcs", [])],
                "bass_root": str(cd.get("bass_root", "C2")),
                "voicing": list(cd.get("voicing", [])),
            }

        fallback_cname = next(iter(out_chords))
        out_secs: List[Dict[str, Any]] = []
        for s_idx, sec in enumerate(raw["sections"]):
            out_bars: List[Dict[str, Any]] = []
            for b_raw in sec["bars"]:
                notes_list: List[Dict[str, Any]] = []
                if b_raw.get("lead_cue"):
                    for cn in b_raw["lead_cue"]:
                        si = int(cn["s"])
                        if 0 <= si < len(open_midis):
                            notes_list.append({
                                "beat": float(cn["beat"]),
                                "dur": float(cn["dur"]),
                                "note": midi_to_name(open_midis[si] + int(cn["f"])),
                                "syllable": "Ooh",
                                "art": "vibrato" if float(cn.get("vib", 0)) > 0 else "normal",
                            })
                    solo_m: Optional[str] = "guided_riff"
                elif b_raw.get("lyric_words"):
                    words = b_raw["lyric_words"]
                    cname_0 = b_raw["chords"][0]["chord"] if b_raw.get("chords") else fallback_cname
                    tpcs = out_chords[cname_0]["triad_pcs"]
                    for wi, wd in enumerate(words):
                        nb = float(wd["beat"])
                        nxt_b = float(words[wi + 1]["beat"]) if wi + 1 < len(words) else float(meta["time_sig"][0])
                        pc = tpcs[wi % len(tpcs)]
                        m_val = 60 + pc
                        if m_val > 67:
                            m_val -= 12
                        notes_list.append({
                            "beat": nb,
                            "dur": max(0.35, min(1.8, (nxt_b - nb) * 0.85)),
                            "note": midi_to_name(m_val),
                            "syllable": str(wd["text"]),
                            "art": "normal",
                        })
                    solo_m = None
                else:
                    solo_m = "improv_zone"

                out_bars.append({
                    "chords": b_raw["chords"],
                    "lyric_line": b_raw.get("lyric_line", ""),
                    "lyric_next": b_raw.get("lyric_next", ""),
                    "solo_mode": solo_m,
                    "notes": notes_list,
                    "is_final_hit": bool(b_raw.get("is_final_hit", False)),
                    "is_final_sustain": bool(b_raw.get("is_final_sustain", False)),
                })

            is_voc = bool(sec.get("is_vocal", True))
            out_secs.append({
                "id": int(sec.get("id", s_idx + 1)),
                "name": str(sec["name"]),
                "subtitle": str(sec.get("subtitle", "")),
                "kind": "verse" if is_voc else "vocal_solo",
                "color_hex": str(sec.get("color_hex", "#38C2F8")),
                "scale": str(sec["scale"]),
                "drum_groove": str(sec.get("drum_groove", "")),
                "bass_pattern": str(sec.get("bass_pattern", "")),
                "dyn": float(sec.get("dyn", 0.85)),
                "tip": str(sec.get("play_zone", {}).get("tip", "")),
                "bars": out_bars,
            })

        return {
            "schema": "vocal_trainer_v1",
            "meta": {
                "title": meta["title"],
                "artist": meta.get("artist", ""),
                "genre": "Jam Adaptation",
                "difficulty": 3,
                "bpm": float(meta["bpm"]),
                "time_sig": meta.get("time_sig", [4, 4]),
                "key": meta.get("key", ""),
                "prefer_flats": False,
                "count_in_beats": int(meta.get("count_in_beats", 4)),
                "tail_s": float(meta.get("tail_s", 2.0)),
                "description": "Adapted from jam_backing_v1 chart.",
            },
            "chords": out_chords,
            "scales": raw["scales"],
            "audio_config": raw.get("audio_config", {}),
            "drum_grooves": raw.get("drum_grooves", {}),
            "bass_patterns": raw.get("bass_patterns", {}),
            "sections": out_secs,
        }

    @staticmethod
    def load_raw(json_path: str) -> Dict[str, Any]:
        with open(os.path.abspath(json_path), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        schema = raw.get("schema")
        if schema == "jam_backing_v1":
            return VocalSongCompiler._adapt_jam_backing(raw)
        if schema != "vocal_trainer_v1":
            raise ValueError(f"Unsupported schema {schema!r} in {json_path}")
        return raw

    @staticmethod
    def compile(
        json_path: str,
        transpose_st: int = 0,
        tempo_scale: float = 1.0,
    ) -> VocalSong:
        abs_path = os.path.abspath(json_path)
        raw = VocalSongCompiler.load_raw(abs_path)
        meta = raw["meta"]

        tempo_scale = float(np.clip(tempo_scale, 0.5, 1.5))
        base_bpm = float(meta["bpm"])
        bpm = base_bpm * tempo_scale
        spb = 60.0 / bpm
        ts = meta.get("time_sig", [4, 4])
        bpb = int(ts[0])
        ts_den = int(ts[1]) if len(ts) > 1 else 4
        ci_beats = int(meta.get("count_in_beats", bpb))
        prefer_flats = bool(meta.get("prefer_flats", False))

        orig_key = str(meta.get("key", ""))
        key_label = orig_key if transpose_st == 0 else f"{orig_key} ({transpose_st:+d}st)"

        chords: Dict[str, ChordDef] = {}
        for cname, cd in raw["chords"].items():
            rpc = (int(cd["root_pc"]) + transpose_st) % 12
            tpcs = tuple((int(x) + transpose_st) % 12 for x in cd["triad_pcs"])
            cpcs = tuple((int(x) + transpose_st) % 12 for x in cd.get("color_pcs", []))
            raw_b_midi = Theory.note_to_midi(cd.get("bass_root", "C2")) + transpose_st
            chords[cname] = ChordDef(
                name=cname,
                root_pc=rpc,
                triad_pcs=tpcs,
                color_pcs=cpcs,
                bass_root=midi_to_name(raw_b_midi, prefer_flats),
                voicing=tuple(int(x) for x in cd.get("voicing", [])),
            )

        scales = raw["scales"]
        sections: List[VocalSection] = []
        bars: List[VocalBar] = []
        slots: List[ChordSlot] = []
        notes: List[VocalNote] = []

        t = ci_beats * spb
        ci_end_s = t
        cur_beat = float(ci_beats)
        bar_idx = 0
        slot_idx = 0
        note_idx = 0
        has_vocal_solo = False

        for s_idx, sec in enumerate(raw["sections"]):
            sec_t0 = t
            b_start = bar_idx
            sc_def = scales[sec["scale"]]
            sc_pcs = tuple((int(x) + transpose_st) % 12 for x in sc_def["pcs"])
            sec_kind = str(sec.get("kind", "verse"))
            sec_flats = bool(sc_def.get("prefer_flats", prefer_flats))

            for b_raw in sec["bars"]:
                b_t0 = t
                b_t1 = b_t0 + bpb * spb
                b_chords: List[ChordSlot] = []
                for c_item in b_raw["chords"]:
                    cb0 = float(c_item["beat"])
                    cdur = float(c_item["dur"])
                    cname = str(c_item["chord"])
                    cs = ChordSlot(
                        slot_idx=slot_idx,
                        bar_idx=bar_idx,
                        sec_idx=s_idx,
                        t0=b_t0 + cb0 * spb,
                        t1=b_t0 + (cb0 + cdur) * spb,
                        beat0=cur_beat + cb0,
                        dur_beats=cdur,
                        chord_name=cname,
                    )
                    slots.append(cs)
                    b_chords.append(cs)
                    slot_idx += 1

                solo_mode = b_raw.get("solo_mode")
                if solo_mode in ("guided_riff", "improv_zone") or sec_kind == "vocal_solo":
                    has_vocal_solo = True

                b_notes: List[VocalNote] = []
                for nr in b_raw.get("notes", []):
                    nb0 = float(nr["beat"])
                    ndur_b = float(nr["dur"])
                    n_midi = Theory.note_to_midi(nr["note"]) + transpose_st
                    sl_to = (Theory.note_to_midi(nr["slide_to"]) + transpose_st) if nr.get("slide_to") else None
                    vn = VocalNote(
                        note_idx=note_idx,
                        bar_idx=bar_idx,
                        sec_idx=s_idx,
                        t0=b_t0 + nb0 * spb,
                        t1=b_t0 + (nb0 + ndur_b) * spb,
                        dur_s=max(0.06, ndur_b * spb),
                        beat0=cur_beat + nb0,
                        dur_beats=ndur_b,
                        midi=n_midi,
                        label=midi_to_name(n_midi, sec_flats),
                        syllable=str(nr.get("syllable", "")),
                        word_end=bool(nr.get("word_end", True)),
                        art=str(nr.get("art", "normal")),
                        slide_to_midi=sl_to,
                        vib_depth_cents=float(nr.get("vib_depth_cents", 28.0)),
                        is_solo_riff=(solo_mode == "guided_riff" or sec_kind == "vocal_solo"),
                    )
                    notes.append(vn)
                    b_notes.append(vn)
                    note_idx += 1

                bars.append(VocalBar(
                    bar_idx=bar_idx,
                    bar_num=bar_idx + 1,
                    sec_idx=s_idx,
                    t0=b_t0,
                    t1=b_t1,
                    chords=b_chords,
                    notes=b_notes,
                    lyric_line=str(b_raw.get("lyric_line", "")),
                    lyric_next=str(b_raw.get("lyric_next", "")),
                    solo_mode=solo_mode,
                    is_final_hit=bool(b_raw.get("is_final_hit", False)),
                    is_final_sustain=bool(b_raw.get("is_final_sustain", False)),
                    raw_dict=b_raw,
                ))
                t = b_t1
                cur_beat += bpb
                bar_idx += 1

            sections.append(VocalSection(
                sec_idx=s_idx,
                id=int(sec.get("id", s_idx + 1)),
                name=str(sec["name"]),
                subtitle=str(sec.get("subtitle", "")),
                kind=sec_kind,
                color_hex=str(sec.get("color_hex", "#38C2F8")),
                scale_name=str(sc_def["name"]),
                scale_pcs=sc_pcs,
                prefer_flats=sec_flats,
                drum_groove=str(sec.get("drum_groove", "")),
                bass_pattern=str(sec.get("bass_pattern", "")),
                dyn=float(sec.get("dyn", 0.85)),
                tip=str(sec.get("tip", "")),
                t0=sec_t0,
                t1=t,
                bar_start_idx=b_start,
                bar_end_idx=bar_idx - 1,
            ))

        notes.sort(key=lambda vn: vn.t0)
        for idx_n, vn in enumerate(notes):
            vn.note_idx = idx_n
        slots.sort(key=lambda cs: cs.t0)

        tail_s = float(meta.get("tail_s", 2.0)) / tempo_scale
        total_dur_s = t + max(0.3, tail_s)
        if notes:
            v_min = min(n.midi for n in notes)
            v_max = max(n.midi for n in notes)
        else:
            v_min, v_max = 57.0, 72.0

        return VocalSong(
            raw=raw,
            source_path=abs_path,
            title=str(meta["title"]),
            artist=str(meta.get("artist", "")),
            genre=str(meta.get("genre", "Vocal Training")),
            difficulty=int(meta.get("difficulty", 2)),
            description=str(meta.get("description", "")),
            bpm=bpm,
            spb=spb,
            beats_per_bar=bpb,
            time_sig_den=ts_den,
            count_in_beats=ci_beats,
            key_label=key_label,
            prefer_flats=prefer_flats,
            transpose_st=transpose_st,
            tempo_scale=tempo_scale,
            chords=chords,
            sections=sections,
            bars=bars,
            slots=slots,
            notes=notes,
            note_t0s=[n.t0 for n in notes],
            slot_t0s=[s.t0 for s in slots],
            bar_t0s=[b.t0 for b in bars],
            ci_end_s=ci_end_s,
            total_dur_s=total_dur_s,
            vocal_min_midi=v_min,
            vocal_max_midi=v_max,
            has_vocal_solo=has_vocal_solo,
        )


def compute_auto_transpose(song: VocalSong, profile: VocalRangeProfile) -> int:
    if not song.notes:
        return 0
    midis = np.array([n.midi for n in song.notes], dtype=np.float64)
    med = float(np.median(midis))
    target_mid = 0.5 * (profile.min_midi + profile.max_midi)
    raw_shift = int(round(target_mid - med))
    return int(np.clip(raw_shift, -12, 12))


def discover_song_catalog(songs_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(songs_dir):
        return items
    for fname in sorted(os.listdir(songs_dir)):
        if not fname.lower().endswith(".json"):
            continue
        fpath = os.path.join(songs_dir, fname)
        try:
            s = VocalSongCompiler.compile(fpath)
            items.append({
                "path": fpath,
                "filename": fname,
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
                "range_str": f"{midi_to_name(s.vocal_min_midi, s.prefer_flats)}-{midi_to_name(s.vocal_max_midi, s.prefer_flats)}",
                "description": s.description,
            })
        except Exception:
            continue
    return items


# ==============================================================================
# 3. BATCH & PHRASE-PREVIEW BACKING RENDERER
# ==============================================================================

class SpeakerSafeBackingRenderer:
    def __init__(
        self,
        song: VocalSong,
        range_profile: VocalRangeProfile,
        speaker_safe: bool = True,
        sr: int = SR,
    ) -> None:
        self.song = song
        self.profile = range_profile
        self.speaker_safe = speaker_safe
        self.sr = sr

    @staticmethod
    def _sub_vocal_bass_midi(bass_root_str: str, max_bass_midi: float) -> float:
        m = Theory.note_to_midi(bass_root_str)
        while m > max_bass_midi:
            m -= 12.0
        while m < 26.0:
            m += 12.0
        return float(np.clip(m, 26.0, max_bass_midi))

    def render_backing(
        self,
        metronome: bool = False,
        compute_spectrum_fps: int = 30,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t0 = time.time()
        song = self.song
        spb = song.spb
        acfg = song.raw.get("audio_config", {})
        dk = acfg.get("drum_kit", {})

        if self.speaker_safe:
            vocal_lo_hz = max(72.0, self.profile.fmin_hz)
            vocal_hi_hz = min(1300.0, self.profile.fmax_hz)
            sub_lpf_hz = float(np.clip(vocal_lo_hz * 1.15 if vocal_lo_hz < 100 else 145.0, 92.0, 155.0))
            max_bass_midi = float(np.clip(freq_to_midi(sub_lpf_hz * 0.52), 34.0, 41.0))
            chime_hpf_hz = float(np.clip(vocal_hi_hz * 1.15, 1180.0, 1550.0))
            chime_min_midi = float(min(87.0, np.ceil(freq_to_midi(chime_hpf_hz * 1.08))))
        else:
            max_bass_midi = 43.0
            sub_lpf_hz = 2200.0
            chime_hpf_hz = 135.0
            chime_min_midi = 56.0

        drum_spec = DrumKitSpec(
            name="vocal_studio_kit",
            kick_gain=float(dk.get("kick_gain", 0.90)),
            snare_gain=float(dk.get("snare_gain", 0.72 if self.speaker_safe else 0.86)),
            rim_gain=float(dk.get("rim_gain", 0.74)),
            hat_gain=float(dk.get("hat_gain", 0.74)),
            cymbal_gain=float(dk.get("cymbal_gain", 0.65)),
            kick_hz=(120.0, 46.0) if self.speaker_safe else (150.0, 50.0),
            kick_decay=0.12 if self.speaker_safe else 0.14,
            snare_hz=(186.0, 3800.0),
            snare_decay=0.11 if self.speaker_safe else 0.14,
            hat_c_decay=0.042,
            hat_o_decay=0.38 if self.speaker_safe else 0.48,
            click_hz=float(dk.get("click_hz", 1550.0)),
        )
        drum_eng = DrumEngine(kit=drum_spec, sr=self.sr, seed=404)
        drum_hits: List[DrumHit] = []

        for b in range(song.count_in_beats):
            drum_hits.append(DrumHit(b * spb, "click_hi" if b == 0 else "click", 0.82))
            if b % 2 == 0:
                drum_hits.append(DrumHit(b * spb, "hihat_pedal", 0.42, -0.25))

        if metronome:
            for bar in song.bars:
                for b in range(song.beats_per_bar):
                    drum_hits.append(DrumHit(bar.t0 + b * spb, "click_hi" if b == 0 else "click", 0.44))

        drum_grooves = song.raw.get("drum_grooves", {})
        for sec in song.sections:
            grv = drum_grooves.get(sec.drum_groove)
            if grv is None:
                continue
            if grv.get("crash_on_start"):
                drum_hits.append(DrumHit(sec.t0, "crash", 0.65 * sec.dyn, -0.3))
            for b_i in range(sec.bar_start_idx, sec.bar_end_idx + 1):
                bar = song.bars[b_i]
                if bar.is_final_sustain:
                    continue
                if bar.is_final_hit:
                    drum_hits.append(DrumHit(bar.t0, "kick", 0.85 * sec.dyn, 0.0))
                    drum_hits.append(DrumHit(bar.t0, "crash", 0.72 * sec.dyn, -0.3))
                    continue
                for dh in grv.get("hits", []):
                    hb = float(dh["beat"])
                    if hb >= song.beats_per_bar - 0.01:
                        continue
                    piece = str(dh["piece"])
                    if self.speaker_safe and piece in ("tom_high", "tom_mid", "tom_low"):
                        piece = "sidestick"
                    drum_hits.append(DrumHit(
                        bar.t0 + hb * spb,
                        piece,
                        float(dh["vel"]) * sec.dyn,
                        float(dh.get("pan", 0.0)),
                    ))

        mixer = AudioMixer(sr=self.sr, duration_s=song.total_dur_s + 0.4)
        if drum_hits:
            drum_audio = drum_eng.render(drum_hits, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                drum_audio = ParametricEQ([
                    EQBand("peak", 240.0, -10.0, 0.8),
                    EQBand("peak", 520.0, -10.0, 0.8),
                    EQBand("peak", 880.0, -8.0, 0.8),
                ], sr=self.sr).process(drum_audio)
            mixer.add_track(drum_audio, gain=0.62 if self.speaker_safe else 0.88)

        bass_pats = song.raw.get("bass_patterns", {})
        bass_notes: List[NoteEvent] = []
        for bar in song.bars:
            sec = song.sections[bar.sec_idx]
            if bar.is_final_sustain:
                continue
            for slot in bar.chords:
                cdef = song.chords[slot.chord_name]
                b_root = self._sub_vocal_bass_midi(cdef.bass_root, max_bass_midi)
                if bar.is_final_hit:
                    bass_notes.append(NoteEvent(slot.t0, min(2.4, song.beats_per_bar * spb), b_root, 0.82 * sec.dyn, ring_out_s=0.3))
                    continue
                pat = bass_pats.get(sec.bass_pattern) or [
                    {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
                    {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.72},
                ]
                for bh in pat:
                    hb = float(bh["beat"])
                    if hb >= slot.dur_beats - 0.05:
                        continue
                    iv = float(bh.get("interval", 0))
                    m_val = b_root + iv
                    if self.speaker_safe:
                        while m_val > max_bass_midi:
                            m_val -= 12.0
                        m_val = float(np.clip(m_val, 26.0, max_bass_midi))
                    bass_notes.append(NoteEvent(
                        start_s=slot.t0 + hb * spb,
                        dur_s=max(0.06, float(bh["dur"]) * spb),
                        midi=m_val,
                        velocity=float(bh.get("vel", 0.80)) * sec.dyn,
                        ring_out_s=0.10,
                    ))

        if bass_notes:
            bass_notes.sort(key=lambda n: n.start_s)
            for i in range(len(bass_notes) - 1):
                cur_n, nxt_n = bass_notes[i], bass_notes[i + 1]
                gap = nxt_n.start_s - cur_n.start_s
                if gap <= 0.015:
                    cur_n.dur_s = max(0.03, gap * 0.8)
                    cur_n.ring_out_s = 0.01
                elif cur_n.start_s + cur_n.dur_s > nxt_n.start_s - 0.010:
                    cur_n.dur_s = max(0.04, gap - 0.012)
                    cur_n.ring_out_s = 0.02
            bass_eng = PhysicalGuitarEngine(
                GuitarSpec("bass_pbass", tuning=list(TUNINGS["bass_4"]), decay_s=2.8, brightness=0.30 if self.speaker_safe else 0.56, pick_pos=0.25, body_mix=0.0),
                sr=self.sr, seed=107,
            )
            bass_raw = bass_eng.render(bass_notes, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                bass_proc = ParametricEQ([
                    EQBand("hpf", 34.0),
                    EQBand("lpf", sub_lpf_hz),
                    EQBand("lpf", sub_lpf_hz),
                ], sr=self.sr).process(bass_raw)
                mixer.add_track(bass_proc, gain=0.72)
            else:
                bass_amp = AmpRig(AmpConfig(mode="bass_amp", drive=0.20, cab="bass_8x10", output_level=0.88), sr=self.sr)
                mixer.add_track(bass_amp.process(bass_raw), gain=0.84)

        chord_notes: List[NoteEvent] = []
        for slot in song.slots:
            bar = song.bars[slot.bar_idx]
            sec = song.sections[slot.sec_idx]
            if bar.is_final_sustain:
                continue
            cdef = song.chords[slot.chord_name]
            pcs = list(cdef.triad_pcs) + list(cdef.color_pcs[:1])
            base_oct = chime_min_midi if self.speaker_safe else 48.0
            for k_i, pc in enumerate(pcs[:4]):
                m = float(base_oct + ((pc - int(base_oct % 12)) % 12))
                while m < chime_min_midi and self.speaker_safe:
                    m += 12.0
                if not self.speaker_safe and k_i > 0 and m < 58.0:
                    m += 12.0
                dur_s = min(slot.dur_beats * spb * 0.85, 1.8 if self.speaker_safe else 3.2)
                chord_notes.append(NoteEvent(
                    start_s=slot.t0 + k_i * 0.012,
                    dur_s=max(0.15, dur_s),
                    midi=float(np.clip(m, 48.0, 99.0)),
                    velocity=(0.45 if self.speaker_safe else 0.65) * sec.dyn,
                    ring_out_s=0.14 if self.speaker_safe else 0.25,
                ))

        if chord_notes:
            p_spec = PianoSpec(
                "harmony_chimes",
                "electric_piano",
                decay_s=1.4 if self.speaker_safe else 3.6,
                brightness=0.28 if self.speaker_safe else 0.58,
            )
            p_raw = PianoEngine(p_spec, sr=self.sr, seed=505).render(chord_notes, total_duration_s=song.total_dur_s)
            if self.speaker_safe:
                p_proc = ParametricEQ([
                    EQBand("hpf", chime_hpf_hz),
                    EQBand("hpf", chime_hpf_hz),
                    EQBand("lpf", 4800.0),
                ], sr=self.sr).process(p_raw)
                mixer.add_track(p_proc, gain=0.28)
            else:
                p_proc = ParametricEQ([EQBand("hpf", 130.0), EQBand("lpf", 4800.0)], sr=self.sr).process(p_raw)
                mixer.add_track(p_proc, gain=0.48)

        rev = FDNReverb(mix=0.05 if self.speaker_safe else 0.16, feedback=0.60 if self.speaker_safe else 0.76, sr=self.sr)
        mix = mixer.master(reverb=rev, ceiling_db=-2.0 if self.speaker_safe else -1.0, target_duration_s=song.total_dur_s)

        if self.speaker_safe:
            pocket_eq = ParametricEQ([
                EQBand("peak", 210.0, -8.5, 0.75),
                EQBand("peak", 440.0, -8.5, 0.75),
                EQBand("peak", 820.0, -7.5, 0.75),
            ], sr=self.sr)
            mix = pocket_eq.process(mix)

        spec = self._compute_spectrum(mix[:, 0], mix[:, 1], compute_spectrum_fps)
        print(f"  [BackingSynth] Rendered {'SPEAKER-SAFE' if self.speaker_safe else 'HEADPHONES'} mix in {time.time() - t0:.2f}s ({len(mix)/self.sr:.1f}s)")
        return mix.astype(np.float32), spec

    def render_phrase_preview(self, t_start: float, duration_s: float = 5.0) -> np.ndarray:
        song = self.song
        t_end = t_start + duration_s
        preview_notes: List[NoteEvent] = []
        for vn in song.notes:
            if vn.t1 >= t_start - 0.1 and vn.t0 <= t_end:
                rel_t = max(0.0, vn.t0 - t_start)
                preview_notes.append(NoteEvent(
                    start_s=rel_t,
                    dur_s=vn.dur_s,
                    midi=vn.midi,
                    velocity=0.78,
                    ring_out_s=0.14,
                ))
        if not preview_notes:
            return np.zeros((int(0.2 * self.sr), 2), dtype=np.float32)
        eng = PianoEngine(PianoSpec("guide_ep", "electric_piano", decay_s=2.4, brightness=0.58), sr=self.sr, seed=808)
        raw = eng.render(preview_notes, total_duration_s=duration_s + 0.35)
        return (raw * 0.55).astype(np.float32)

    def _compute_spectrum(self, mix_l: np.ndarray, mix_r: np.ndarray, fps: int) -> np.ndarray:
        win_len = 2048
        hann = np.hanning(win_len)
        freqs = np.fft.rfftfreq(win_len, 1.0 / self.sr)
        edges = np.geomspace(45.0, 6000.0, 17)
        band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
        for b in range(16):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(m):
                band_mat[m, b] = 1.0 / float(np.sum(m))

        n_frames = max(1, int(round(self.song.total_dur_s * fps)))
        mono = np.pad(0.5 * (mix_l + mix_r), (win_len // 2, win_len + 32))
        spec = np.zeros((n_frames, 16), dtype=np.float32)
        for s0 in range(0, n_frames, 512):
            s1 = min(n_frames, s0 + 512)
            starts = [min(len(mono) - win_len, int(round(k * self.sr / float(fps)))) for k in range(s0, s1)]
            batch = np.stack([mono[st:st + win_len] for st in starts], axis=0)
            mag = np.abs(np.fft.rfft(batch * hann[None, :], axis=1))
            spec[s0:s1] = np.clip(np.log1p((mag @ band_mat) * 1.1) / 3.0, 0.06, 1.0)
        return spec


# ==============================================================================
# 3B. REAL-TIME ON-THE-FLY BACKING ENGINE (ZERO PRE-RENDER)
# ==============================================================================

class _RealtimeBassVoice:
    """Stateful 4-point cubic Lagrange waveguide bass voice stepped block-by-block."""

    def __init__(
        self,
        midi: float,
        dur_samples: int,
        vel: float,
        brightness: float,
        ring_out_s: float = 0.10,
        sr: int = SR,
        seed: int = 107,
    ) -> None:
        self.sr = sr
        self.dur_samples = max(64, int(dur_samples))
        self.vel = float(np.clip(vel, 0.08, 1.0))
        f0 = float(np.clip(midi_to_freq(midi), 24.0, 260.0))

        self.alpha = float(np.clip(0.30 - 0.16 * brightness, 0.10, 0.34))
        t60 = max(1.2, min(4.0, 2.8 * math.sqrt(110.0 / max(35.0, f0))))
        self.loss = float(np.clip(10.0 ** (-3.0 / (f0 * t60)), 0.985, 0.9996))

        period = sr / f0
        d_delay = max(6.0, period - self.alpha)
        self.d_int = int(math.floor(d_delay))
        mu = d_delay - self.d_int
        self.c_m1 = (-mu * (mu - 1.0) * (mu - 2.0)) / 6.0
        self.c_0 = ((mu + 1.0) * (mu - 1.0) * (mu - 2.0)) * 0.5
        self.c_p1 = (-(mu + 1.0) * mu * (mu - 2.0)) * 0.5
        self.c_p2 = ((mu + 1.0) * mu * (mu - 1.0)) / 6.0

        d0 = max(4, int(round(period)))
        p_pos = 0.25
        tx = np.linspace(0.0, 1.0, d0, endpoint=False)
        vel_wave = np.where(tx < p_pos, 1.0 - p_pos, -p_pos)
        fc = (1200.0 + 1800.0 * brightness) * (0.75 + 0.35 * self.vel)
        b_f, a_f = DSP.butter_ba(2, fc, "low", sr)
        rep = signal.lfilter(b_f, a_f, np.tile(vel_wave, 3))[d0 : 2 * d0]
        rep -= np.mean(rep)
        rep /= (np.max(np.abs(rep)) + 1e-12)

        noise_len = int(0.016 * sr)
        rng = np.random.default_rng(seed + int(round(midi * 13)))
        b_n, a_n = DSP.butter_ba(2, (280.0, 2400.0), "band", sr)
        nb = signal.lfilter(b_n, a_n, rng.standard_normal(noise_len)) * np.hanning(noise_len * 2)[noise_len:]
        nb /= (np.max(np.abs(nb)) + 1e-12)

        exc_len = max(d0, noise_len)
        self.exc = np.zeros(exc_len, dtype=np.float64)
        self.exc[:d0] += rep * 0.52 * self.vel
        self.exc[:noise_len] += nb * 0.16 * self.vel
        self.exc_pos = 0

        self.max_d = self.d_int + 8
        self.ring = np.zeros(self.max_d + 2048, dtype=np.float64)
        self.prev_delayed = 0.0
        self.sample_pos = 0
        self.rel_tau = max(0.012, min(0.08, ring_out_s * 0.30))
        self.total_samples = self.dur_samples + int(max(0.02, ring_out_s) * sr)
        self.done = False

    def trigger_release(self) -> None:
        self.dur_samples = min(self.dur_samples, self.sample_pos)
        self.total_samples = min(self.total_samples, self.sample_pos + int(0.03 * self.sr))

    def step(self, frames: int) -> np.ndarray:
        if self.done or frames <= 0:
            return np.zeros(frames, dtype=np.float64)
        need = self.max_d + frames
        if need > len(self.ring):
            self.ring = np.pad(self.ring, (0, need - len(self.ring)))

        out = np.zeros(frames, dtype=np.float64)
        b0 = 1.0 - self.alpha
        b1 = self.alpha
        d_int = self.d_int
        pos = 0
        while pos < frames:
            k = max(1, min(128, d_int - 2, frames - pos))
            w = self.max_d + pos + np.arange(k)
            delayed = (
                self.c_m1 * self.ring[w - d_int + 1]
                + self.c_0 * self.ring[w - d_int]
                + self.c_p1 * self.ring[w - d_int - 1]
                + self.c_p2 * self.ring[w - d_int - 2]
            )
            delayed_prev = np.empty_like(delayed)
            delayed_prev[0] = self.prev_delayed
            delayed_prev[1:] = delayed[:-1]
            self.prev_delayed = float(delayed[-1])
            filtered = b0 * delayed + b1 * delayed_prev

            if self.exc_pos < len(self.exc):
                e_take = min(k, len(self.exc) - self.exc_pos)
                exc_blk = np.zeros(k, dtype=np.float64)
                exc_blk[:e_take] = self.exc[self.exc_pos : self.exc_pos + e_take]
                self.exc_pos += e_take
            else:
                exc_blk = 0.0

            blk = filtered * self.loss + exc_blk
            self.ring[self.max_d + pos : self.max_d + pos + k] = blk
            out[pos : pos + k] = blk
            pos += k

        self.ring[: self.max_d] = self.ring[frames : frames + self.max_d].copy()
        self.ring[self.max_d :] = 0.0

        idx = self.sample_pos + np.arange(frames, dtype=np.float64)
        over = idx - self.dur_samples
        mask = over > 0.0
        if np.any(mask):
            out[mask] *= np.exp(-over[mask] / (self.rel_tau * self.sr))
        fade_len = max(1.0, 0.008 * self.sr)
        end_fade = idx >= (self.total_samples - fade_len)
        if np.any(end_fade):
            out[end_fade] *= np.clip((self.total_samples - idx[end_fade]) / fade_len, 0.0, 1.0)

        self.sample_pos += frames
        if self.sample_pos >= self.total_samples:
            self.done = True
        return out


class _RealtimeEPVoice:
    """Stateful vectorized additive electric-piano voice (6 partials)."""

    def __init__(
        self,
        midi: float,
        dur_samples: int,
        vel: float,
        decay_s: float,
        brightness: float,
        ring_out_s: float,
        sr: int = SR,
    ) -> None:
        self.sr = sr
        self.dur_samples = max(64, int(dur_samples))
        self.total_samples = self.dur_samples + int(max(0.04, ring_out_s) * sr)
        self.rel_tau = max(0.018, min(0.11, ring_out_s * 0.28))

        f0 = float(np.clip(midi_to_freq(midi), 28.0, 4200.0))
        vel_c = float(np.clip(vel, 0.08, 1.0))

        fns, amps, decs, phs = [], [], [], []
        for n in range(1, 7):
            fn = n * f0 * (1.0 + 0.00022 * n * n)
            if fn >= 0.44 * sr:
                break
            tau = max(0.02, (decay_s / (1.0 + 0.32 * (n - 1))) * (0.8 + 0.4 * vel_c))
            amp = (1.0 / (n ** 1.18)) * math.exp(-0.28 * (n - 1) * (1.0 - brightness)) * vel_c * 0.30
            fns.append(fn)
            amps.append(amp)
            decs.append(math.exp(-1.0 / (tau * sr)))
            phs.append(0.21 * n)

        self.ph_inc = (2.0 * math.pi * np.array(fns, dtype=np.float64)) / sr
        self.amps = np.array(amps, dtype=np.float64)
        self.dec_per_samp = np.array(decs, dtype=np.float64)
        self.phases = np.array(phs, dtype=np.float64)

        pan = float(np.clip((midi - 60.0) / 42.0, -0.35, 0.35))
        th = (pan + 1.0) * math.pi * 0.25
        self.gl, self.gr = math.cos(th), math.sin(th)
        self.sample_pos = 0
        self.done = False

    def step(self, frames: int) -> np.ndarray:
        if self.done or frames <= 0 or len(self.ph_inc) == 0:
            self.done = True
            return np.zeros((frames, 2), dtype=np.float64)

        s_vec = np.arange(frames, dtype=np.float64)
        ph = self.phases[:, None] + self.ph_inc[:, None] * s_vec[None, :]
        env = self.amps[:, None] * (self.dec_per_samp[:, None] ** s_vec[None, :])
        mono = np.sum(np.sin(ph) * env, axis=0)

        self.phases = (self.phases + self.ph_inc * frames) % (2.0 * math.pi)
        self.amps *= (self.dec_per_samp ** frames)

        idx = self.sample_pos + s_vec
        if self.sample_pos < int(0.020 * self.sr):
            mono *= 1.0 - np.exp(-idx / (0.003 * self.sr))
        over = idx - self.dur_samples
        m_rel = over > 0.0
        if np.any(m_rel):
            mono[m_rel] *= np.exp(-over[m_rel] / (self.rel_tau * self.sr))
        fade_len = max(1.0, 0.008 * self.sr)
        m_fade = idx >= (self.total_samples - fade_len)
        if np.any(m_fade):
            mono[m_fade] *= np.clip((self.total_samples - idx[m_fade]) / fade_len, 0.0, 1.0)

        self.sample_pos += frames
        if self.sample_pos >= self.total_samples or float(np.max(self.amps)) < 1e-5:
            self.done = True

        return np.column_stack((mono * self.gl, mono * self.gr))


class _RealtimeEQ:
    """Stateful block-by-block SOS parametric EQ for stereo (N, 2) buffers."""

    def __init__(self, bands: List[EQBand], sr: int = SR) -> None:
        rows: List[np.ndarray] = []
        for b in bands:
            fc = float(np.clip(b.freq_hz, 12.0, 0.47 * sr))
            if b.kind == "hpf":
                rows.append(DSP.butter_sos(2, fc, "high", sr))
            elif b.kind == "lpf":
                rows.append(DSP.butter_sos(2, fc, "low", sr))
            elif abs(b.gain_db) > 0.01:
                A = 10.0 ** (b.gain_db / 40.0)
                w0 = 2.0 * math.pi * fc / sr
                cw, sw = math.cos(w0), math.sin(w0)
                q = max(0.2, b.q)
                if b.kind == "low_shelf":
                    alpha = sw * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
                    sq = 2.0 * math.sqrt(A) * alpha
                    b0 = A * ((A + 1.0) - (A - 1.0) * cw + sq)
                    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
                    b2 = A * ((A + 1.0) - (A - 1.0) * cw - sq)
                    a0 = (A + 1.0) + (A - 1.0) * cw + sq
                    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
                    a2 = (A + 1.0) + (A - 1.0) * cw - sq
                elif b.kind == "high_shelf":
                    alpha = sw * 0.5 * math.sqrt(max(1e-4, (A + 1.0 / A) * (1.0 / min(q, 1.5) - 1.0) + 2.0))
                    sq = 2.0 * math.sqrt(A) * alpha
                    b0 = A * ((A + 1.0) + (A - 1.0) * cw + sq)
                    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
                    b2 = A * ((A + 1.0) - (A - 1.0) * cw - sq)
                    a0 = (A + 1.0) - (A - 1.0) * cw + sq
                    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
                    a2 = (A + 1.0) - (A - 1.0) * cw - sq
                else:
                    alpha = sw / (2.0 * q)
                    b0, b1, b2 = 1.0 + alpha * A, -2.0 * cw, 1.0 - alpha * A
                    a0, a1, a2 = 1.0 + alpha / A, -2.0 * cw, 1.0 - alpha / A
                rows.append(np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64))

        self.sos = np.vstack(rows) if rows else np.zeros((0, 6), dtype=np.float64)
        self.zi = np.zeros((len(self.sos), 2, 2), dtype=np.float64)

    def reset(self) -> None:
        self.zi.fill(0.0)

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(self.sos) == 0 or len(x) == 0:
            return x
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


class _RealtimeFDNReverb:
    """Stateful 8-channel Hadamard FDN stereo reverb operating on small blocks."""

    def __init__(self, mix: float = 0.05, feedback: float = 0.60, damping: float = 0.35, sr: int = SR) -> None:
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.feedback = float(np.clip(feedback, 0.1, 0.94))
        self.damping = float(np.clip(damping, 0.05, 0.90))
        base = np.array([1279, 1487, 1721, 1993, 2267, 2557, 2861, 3187], dtype=np.float64)
        self.delays = np.maximum(64, np.round(base * (sr / 44100.0)).astype(np.int64))
        self.min_d = int(np.min(self.delays))
        self.buf_len = 8192  # power of 2 > max(delays) + min_d
        self.buf = np.zeros((self.buf_len, 8), dtype=np.float64)
        self.wp = 0

        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(3):
            h = np.block([[h, h], [h, -h]])
        self.hadamard = h / math.sqrt(8.0)
        self.b_d = np.array([1.0 - self.damping], dtype=np.float64)
        self.a_d = np.array([1.0, -self.damping], dtype=np.float64)
        self.zi = np.zeros((1, 8), dtype=np.float64)

    def reset(self) -> None:
        self.buf.fill(0.0)
        self.wp = 0
        self.zi.fill(0.0)

    def process(self, st: np.ndarray) -> np.ndarray:
        if self.mix <= 1e-4 or len(st) == 0:
            return st
        n = len(st)
        out = np.empty_like(st)
        mask = self.buf_len - 1
        pos = 0
        while pos < n:
            k = min(self.min_d, n - pos)
            offs = np.arange(k, dtype=np.int64)
            delayed = np.empty((k, 8), dtype=np.float64)
            for c in range(8):
                r_idx = (self.wp - int(self.delays[c]) + offs) & mask
                delayed[:, c] = self.buf[r_idx, c]

            damped, self.zi = signal.lfilter(self.b_d, self.a_d, delayed, axis=0, zi=self.zi)
            in_8 = np.empty((k, 8), dtype=np.float64)
            in_8[:, 0::2] = st[pos : pos + k, 0:1] * 0.5
            in_8[:, 1::2] = st[pos : pos + k, 1:2] * 0.5

            w_vals = in_8 + self.feedback * (damped @ self.hadamard)
            w_idx = (self.wp + offs) & mask
            self.buf[w_idx, :] = w_vals
            self.wp = int((self.wp + k) & mask)

            wet_l = (w_vals[:, 0] + w_vals[:, 2] + w_vals[:, 4] + w_vals[:, 6]) * 0.35
            wet_r = (w_vals[:, 1] + w_vals[:, 3] + w_vals[:, 5] + w_vals[:, 7]) * 0.35
            out[pos : pos + k, 0] = (1.0 - 0.35 * self.mix) * st[pos : pos + k, 0] + self.mix * wet_l
            out[pos : pos + k, 1] = (1.0 - 0.35 * self.mix) * st[pos : pos + k, 1] + self.mix * wet_r
            pos += k
        return out


class RealtimeBackingEngine:
    """
    Zero-pre-render, real-time block synthesizer compatible with VocalSong.
    Generates 512-sample stereo blocks on the fly in <1ms and maintains
    a live 16-band RTA spectrum buffer.
    """

    def __init__(
        self,
        song: VocalSong,
        range_profile: VocalRangeProfile,
        speaker_safe: bool = True,
        metronome: bool = False,
        sr: int = SR,
    ) -> None:
        self._lock = threading.Lock()
        self.sr = sr
        self.metronome = metronome
        self._drum_cache: Dict[str, np.ndarray] = {}
        self._rta_ring = np.zeros(2048, dtype=np.float32)
        self._rta_smooth = np.zeros(16, dtype=np.float32)

        freqs = np.fft.rfftfreq(2048, 1.0 / sr)
        edges = np.geomspace(45.0, 6000.0, 17)
        self._band_mat = np.zeros((len(freqs), 16), dtype=np.float32)
        for b in range(16):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if np.any(m):
                self._band_mat[m, b] = 1.0 / float(np.sum(m))
        self._hann = np.hanning(2048).astype(np.float32)

        self.reconfigure(song, range_profile, speaker_safe=speaker_safe, metronome=metronome)

    def reconfigure(
        self,
        song: VocalSong,
        range_profile: VocalRangeProfile,
        speaker_safe: bool = True,
        metronome: Optional[bool] = None,
    ) -> None:
        with self._lock:
            self.song = song
            self.profile = range_profile
            self.speaker_safe = speaker_safe
            if metronome is not None:
                self.metronome = metronome

            spb = song.spb
            acfg = song.raw.get("audio_config", {})
            dk = acfg.get("drum_kit", {})

            if speaker_safe:
                vocal_lo_hz = max(72.0, range_profile.fmin_hz)
                vocal_hi_hz = min(1300.0, range_profile.fmax_hz)
                sub_lpf_hz = float(np.clip(vocal_lo_hz * 1.15 if vocal_lo_hz < 100 else 145.0, 92.0, 155.0))
                max_bass_midi = float(np.clip(freq_to_midi(sub_lpf_hz * 0.52), 34.0, 41.0))
                chime_hpf_hz = float(np.clip(vocal_hi_hz * 1.15, 1180.0, 1550.0))
                chime_min_midi = float(min(87.0, np.ceil(freq_to_midi(chime_hpf_hz * 1.08))))
            else:
                max_bass_midi = 43.0
                sub_lpf_hz = 2200.0
                chime_hpf_hz = 135.0
                chime_min_midi = 56.0

            self._drum_spec = DrumKitSpec(
                name="vocal_studio_kit",
                kick_gain=float(dk.get("kick_gain", 0.90)),
                snare_gain=float(dk.get("snare_gain", 0.72 if speaker_safe else 0.86)),
                rim_gain=float(dk.get("rim_gain", 0.74)),
                hat_gain=float(dk.get("hat_gain", 0.74)),
                cymbal_gain=float(dk.get("cymbal_gain", 0.65)),
                kick_hz=(120.0, 46.0) if speaker_safe else (150.0, 50.0),
                kick_decay=0.12 if speaker_safe else 0.14,
                snare_hz=(186.0, 3800.0),
                snare_decay=0.11 if speaker_safe else 0.14,
                hat_c_decay=0.042,
                hat_o_decay=0.38 if speaker_safe else 0.48,
                click_hz=float(dk.get("click_hz", 1550.0)),
            )
            self._drum_eng = DrumEngine(kit=self._drum_spec, sr=self.sr, seed=404)
            self._drum_cache.clear()

            drums: List[Tuple[int, str, float, float]] = []
            for b in range(song.count_in_beats):
                drums.append((int(round(b * spb * self.sr)), "click_hi" if b == 0 else "click", 0.82, 0.0))
                if b % 2 == 0:
                    drums.append((int(round(b * spb * self.sr)), "hihat_pedal", 0.42, -0.25))
            if self.metronome:
                for bar in song.bars:
                    for b in range(song.beats_per_bar):
                        drums.append((int(round((bar.t0 + b * spb) * self.sr)), "click_hi" if b == 0 else "click", 0.44, 0.0))

            drum_grooves = song.raw.get("drum_grooves", {})
            for sec in song.sections:
                grv = drum_grooves.get(sec.drum_groove)
                if grv is None:
                    continue
                if grv.get("crash_on_start"):
                    drums.append((int(round(sec.t0 * self.sr)), "crash", 0.65 * sec.dyn, -0.3))
                for b_i in range(sec.bar_start_idx, sec.bar_end_idx + 1):
                    bar = song.bars[b_i]
                    if bar.is_final_sustain:
                        continue
                    if bar.is_final_hit:
                        drums.append((int(round(bar.t0 * self.sr)), "kick", 0.85 * sec.dyn, 0.0))
                        drums.append((int(round(bar.t0 * self.sr)), "crash", 0.72 * sec.dyn, -0.3))
                        continue
                    for dh in grv.get("hits", []):
                        hb = float(dh["beat"])
                        if hb >= song.beats_per_bar - 0.01:
                            continue
                        piece = str(dh["piece"])
                        if speaker_safe and piece in ("tom_high", "tom_mid", "tom_low"):
                            piece = "sidestick"
                        drums.append((int(round((bar.t0 + hb * spb) * self.sr)), piece, float(dh["vel"]) * sec.dyn, float(dh.get("pan", 0.0))))
            drums.sort(key=lambda x: x[0])
            self._drum_evts = drums
            self._drum_t_samps = [x[0] for x in drums]

            bass_pats = song.raw.get("bass_patterns", {})
            bass_raw_list: List[List[Any]] = []
            for bar in song.bars:
                sec = song.sections[bar.sec_idx]
                if bar.is_final_sustain:
                    continue
                for slot in bar.chords:
                    cdef = song.chords[slot.chord_name]
                    b_root = SpeakerSafeBackingRenderer._sub_vocal_bass_midi(cdef.bass_root, max_bass_midi)
                    if bar.is_final_hit:
                        bass_raw_list.append([slot.t0, min(2.4, song.beats_per_bar * spb), b_root, 0.82 * sec.dyn, 0.30])
                        continue
                    pat = bass_pats.get(sec.bass_pattern) or [
                        {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
                        {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.72},
                    ]
                    for bh in pat:
                        hb = float(bh["beat"])
                        if hb >= slot.dur_beats - 0.05:
                            continue
                        m_val = b_root + float(bh.get("interval", 0))
                        if speaker_safe:
                            while m_val > max_bass_midi:
                                m_val -= 12.0
                            m_val = float(np.clip(m_val, 26.0, max_bass_midi))
                        bass_raw_list.append([slot.t0 + hb * spb, max(0.06, float(bh["dur"]) * spb), m_val, float(bh.get("vel", 0.80)) * sec.dyn, 0.10])

            bass_raw_list.sort(key=lambda x: x[0])
            for i in range(len(bass_raw_list) - 1):
                gap = bass_raw_list[i + 1][0] - bass_raw_list[i][0]
                if gap <= 0.015:
                    bass_raw_list[i][1] = max(0.03, gap * 0.8)
                    bass_raw_list[i][4] = 0.01
                elif bass_raw_list[i][0] + bass_raw_list[i][1] > bass_raw_list[i + 1][0] - 0.010:
                    bass_raw_list[i][1] = max(0.04, gap - 0.012)
                    bass_raw_list[i][4] = 0.02
            self._bass_evts = [(int(round(t0 * self.sr)), int(round(d * self.sr)), m, v, ro) for t0, d, m, v, ro in bass_raw_list]
            self._bass_t_samps = [x[0] for x in self._bass_evts]

            ep_list: List[Tuple[int, int, float, float, float]] = []
            for slot in song.slots:
                bar = song.bars[slot.bar_idx]
                sec = song.sections[slot.sec_idx]
                if bar.is_final_sustain:
                    continue
                cdef = song.chords[slot.chord_name]
                pcs = list(cdef.triad_pcs) + list(cdef.color_pcs[:1])
                base_oct = chime_min_midi if speaker_safe else 48.0
                for k_i, pc in enumerate(pcs[:4]):
                    m = float(base_oct + ((pc - int(base_oct % 12)) % 12))
                    while m < chime_min_midi and speaker_safe:
                        m += 12.0
                    if not speaker_safe and k_i > 0 and m < 58.0:
                        m += 12.0
                    dur_s = min(slot.dur_beats * spb * 0.85, 1.8 if speaker_safe else 3.2)
                    ep_list.append((
                        int(round((slot.t0 + k_i * 0.012) * self.sr)),
                        int(round(max(0.15, dur_s) * self.sr)),
                        float(np.clip(m, 48.0, 99.0)),
                        (0.45 if speaker_safe else 0.65) * sec.dyn,
                        0.14 if speaker_safe else 0.25,
                    ))
            ep_list.sort(key=lambda x: x[0])
            self._ep_evts = ep_list
            self._ep_t_samps = [x[0] for x in ep_list]

            self._drum_gain = 0.62 if speaker_safe else 0.88
            self._bass_gain = 0.72 if speaker_safe else 0.84
            self._ep_gain = 0.28 if speaker_safe else 0.48
            self._bass_bright = 0.30 if speaker_safe else 0.56
            self._ep_decay = 1.4 if speaker_safe else 3.6
            self._ep_bright = 0.28 if speaker_safe else 0.58
            self._ceiling = 10.0 ** ((-2.0 if speaker_safe else -1.0) / 20.0)

            self._drum_eq = _RealtimeEQ(
                [EQBand("peak", 240.0, -10.0, 0.8), EQBand("peak", 520.0, -10.0, 0.8), EQBand("peak", 880.0, -8.0, 0.8)]
                if speaker_safe else [],
                self.sr,
            )
            self._bass_eq = _RealtimeEQ(
                [EQBand("hpf", 34.0), EQBand("lpf", sub_lpf_hz), EQBand("lpf", sub_lpf_hz)]
                if speaker_safe else [EQBand("hpf", 30.0), EQBand("lpf", 3800.0)],
                self.sr,
            )
            self._ep_eq = _RealtimeEQ(
                [EQBand("hpf", chime_hpf_hz), EQBand("hpf", chime_hpf_hz), EQBand("lpf", 4800.0)]
                if speaker_safe else [EQBand("hpf", 130.0), EQBand("lpf", 4800.0)],
                self.sr,
            )
            self._master_eq = _RealtimeEQ(
                [EQBand("hpf", 26.0), EQBand("peak", 210.0, -8.5, 0.75), EQBand("peak", 440.0, -8.5, 0.75), EQBand("peak", 820.0, -7.5, 0.75)]
                if speaker_safe else [EQBand("hpf", 26.0)],
                self.sr,
            )
            self._reverb = _RealtimeFDNReverb(mix=0.05 if speaker_safe else 0.16, feedback=0.60 if speaker_safe else 0.76, sr=self.sr)

            self._active_drums: List[List[Any]] = []
            self._active_bass: List[_RealtimeBassVoice] = []
            self._active_ep: List[_RealtimeEPVoice] = []
            self._next_drum_i = 0
            self._next_bass_i = 0
            self._next_ep_i = 0
            self.total_samples = max(1, int(round(song.total_dur_s * self.sr)))

    def seek(self, sample_idx: int, keep_tails: bool = False) -> None:
        with self._lock:
            s = max(0, int(sample_idx))
            self._next_drum_i = bisect.bisect_left(self._drum_t_samps, s)
            self._next_bass_i = bisect.bisect_left(self._bass_t_samps, s)
            self._next_ep_i = bisect.bisect_left(self._ep_t_samps, s)
            if not keep_tails:
                self._active_drums.clear()
                self._active_bass.clear()
                self._active_ep.clear()
                self._drum_eq.reset()
                self._bass_eq.reset()
                self._ep_eq.reset()
                self._master_eq.reset()
                self._reverb.reset()

                # Trigger chord notes currently ringing at seek target
                if s > 0:
                    look_i = max(0, self._next_ep_i - 12)
                    for idx in range(look_i, self._next_ep_i):
                        t_s, dur_s, midi, vel, ro = self._ep_evts[idx]
                        rem = (t_s + dur_s) - s
                        if rem > int(0.08 * self.sr):
                            self._active_ep.append(_RealtimeEPVoice(midi, rem, vel * 0.75, self._ep_decay, self._ep_bright, ro, self.sr))

    def _get_drum_buf(self, piece: str, pan: float) -> np.ndarray:
        key = f"{piece}_{round(pan, 2)}"
        buf = self._drum_cache.get(key)
        if buf is None:
            buf = self._drum_eng.synth_piece(DrumHit(0.0, piece, 1.0, pan)).astype(np.float64)
            self._drum_cache[key] = buf
        return buf

    def render_block(self, start_idx: int, frames: int) -> np.ndarray:
        with self._lock:
            if frames <= 0:
                return np.zeros((0, 2), dtype=np.float32)
            end_idx = start_idx + frames

            # 1. Drums
            while self._next_drum_i < len(self._drum_evts) and self._drum_evts[self._next_drum_i][0] < end_idx:
                t_s, piece, vel, pan = self._drum_evts[self._next_drum_i]
                self._next_drum_i += 1
                if t_s < start_idx - int(0.05 * self.sr):
                    continue
                if piece in ("hihat_closed", "hihat_pedal"):
                    for v in self._active_drums:
                        if v[3]:
                            v[4] = True
                buf = self._get_drum_buf(piece, pan)
                off = max(0, t_s - start_idx)
                self._active_drums.append([buf, -off, float(vel), piece == "hihat_open", False])

            drum_bus = np.zeros((frames, 2), dtype=np.float64)
            kept_drums = []
            for v in self._active_drums:
                buf, cur, gain, is_oh, choked = v
                if cur < 0:
                    dst0 = -cur
                    src0 = 0
                else:
                    dst0 = 0
                    src0 = cur
                take = min(frames - dst0, len(buf) - src0)
                if take > 0:
                    seg = buf[src0 : src0 + take] * gain
                    if choked:
                        seg = seg * np.exp(-np.arange(take, dtype=np.float64) / (0.008 * self.sr))[:, None]
                    drum_bus[dst0 : dst0 + take] += seg
                v[1] = cur + frames
                if not choked and v[1] < len(buf):
                    kept_drums.append(v)
            self._active_drums = kept_drums
            drum_bus = self._drum_eq.process(drum_bus) * self._drum_gain

            # 2. Bass
            while self._next_bass_i < len(self._bass_evts) and self._bass_evts[self._next_bass_i][0] < end_idx:
                t_s, dur_s, midi, vel, ro = self._bass_evts[self._next_bass_i]
                self._next_bass_i += 1
                if t_s < start_idx - int(0.05 * self.sr):
                    continue
                for bv in self._active_bass:
                    bv.trigger_release()
                self._active_bass.append(_RealtimeBassVoice(midi, dur_s, vel, self._bass_bright, ro, self.sr))

            bass_mono = np.zeros(frames, dtype=np.float64)
            kept_bass = []
            for bv in self._active_bass:
                bass_mono += bv.step(frames)
                if not bv.done:
                    kept_bass.append(bv)
            self._active_bass = kept_bass
            bass_bus = self._bass_eq.process(np.column_stack((bass_mono, bass_mono))) * self._bass_gain

            # 3. Harmony Chimes
            while self._next_ep_i < len(self._ep_evts) and self._ep_evts[self._next_ep_i][0] < end_idx:
                t_s, dur_s, midi, vel, ro = self._ep_evts[self._next_ep_i]
                self._next_ep_i += 1
                if t_s < start_idx - int(0.05 * self.sr):
                    continue
                self._active_ep.append(_RealtimeEPVoice(midi, dur_s, vel, self._ep_decay, self._ep_bright, ro, self.sr))

            ep_bus = np.zeros((frames, 2), dtype=np.float64)
            kept_ep = []
            for ev in self._active_ep:
                ep_bus += ev.step(frames)
                if not ev.done:
                    kept_ep.append(ev)
            self._active_ep = kept_ep
            ep_bus = self._ep_eq.process(ep_bus) * self._ep_gain

            # 4. Master Bus
            mix = drum_bus + bass_bus + ep_bus
            mix = self._reverb.process(mix)
            mix = self._master_eq.process(mix)
            mix = self._ceiling * np.tanh(mix / max(1e-4, self._ceiling))
            out = mix.astype(np.float32)

            mono = 0.5 * (out[:, 0] + out[:, 1])
            n_m = len(mono)
            if n_m >= 2048:
                self._rta_ring[:] = mono[-2048:]
            else:
                self._rta_ring[:-n_m] = self._rta_ring[n_m:].copy()
                self._rta_ring[-n_m:] = mono
            return out

    def get_live_spectrum(self) -> np.ndarray:
        with self._lock:
            mag = np.abs(np.fft.rfft(self._rta_ring * self._hann))
            raw = np.clip(np.log1p((mag @ self._band_mat) * 1.1) / 3.0, 0.06, 1.0)
            self._rta_smooth = 0.65 * self._rta_smooth + 0.35 * raw
            return self._rta_smooth.copy()


# ==============================================================================
# 4. REAL-TIME YIN PITCH TRACKER & SPEAKER-BLEED REJECTION
# ==============================================================================

@dataclass
class PitchFrame:
    t: float
    voiced: bool
    hz: float
    midi: float
    conf: float
    rms: float
    vib_hz: float
    vib_cents: float
    bleed_blocked: bool
    center_midi: float = 0.0


class YinPitchTracker:
    def __init__(
        self,
        sr: int = SR,
        win_size: int = 2048,
        hop_size: int = 512,
        fmin_hz: float = 75.0,
        fmax_hz: float = 1120.0,
    ) -> None:
        self._lock = threading.Lock()
        self.sr = sr
        self.win_size = win_size
        self.hop_size = hop_size
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)

        self.speaker_safe: bool = True
        self.noise_floor_rms: float = 0.0032
        self.bleed_ratio: float = 0.85
        self.yin_thresh: float = 0.145
        self.enable_echo_suppress: bool = True

        self._bp_sos: np.ndarray = self._make_bp_sos(self.fmin_hz, self.fmax_hz)
        self._mic_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0
        self._ref_zi: np.ndarray = signal.sosfilt_zi(self._bp_sos) * 0.0

        self._mic_ring = np.zeros(win_size, dtype=np.float64)
        self._ref_ring = np.zeros(8192, dtype=np.float64)
        self._ref_rms_env: float = 0.0

        self._recent_midis: Deque[float] = deque(maxlen=3)
        self._vib_history: Deque[Tuple[float, float]] = deque(maxlen=42)
        self._anchor_midi: Optional[float] = None
        self._smooth_midi: float = 0.0
        self._unvoiced_run: int = 100
        self._voiced_state: bool = False
        self._pending_leap: Optional[Tuple[float, float]] = None
        self.last_frame = PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0)

    def _make_bp_sos(self, fmin_hz: float, fmax_hz: float) -> np.ndarray:
        lo = float(np.clip(max(60.0, fmin_hz * 0.90), 45.0, 600.0))
        hi = float(np.clip(fmax_hz * 1.22, lo + 80.0, 0.46 * self.sr))
        return DSP.butter_sos(4, (lo, hi), "band", self.sr)

    def get_last_frame(self) -> PitchFrame:
        with self._lock:
            return self.last_frame

    def set_speaker_safe(self, enabled: bool) -> None:
        with self._lock:
            self.speaker_safe = bool(enabled)
            self.enable_echo_suppress = bool(enabled)

    def set_range(self, fmin_hz: float, fmax_hz: float) -> None:
        with self._lock:
            self.fmin_hz = float(np.clip(fmin_hz, 55.0, 500.0))
            self.fmax_hz = float(np.clip(fmax_hz, self.fmin_hz + 150.0, 1500.0))
            self._bp_sos = self._make_bp_sos(self.fmin_hz, self.fmax_hz)
            self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
            self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0

    def reset_buffers(self) -> None:
        with self._lock:
            self._mic_ring.fill(0.0)
            self._ref_ring.fill(0.0)
            self._ref_rms_env = 0.0
            self._recent_midis.clear()
            self._vib_history.clear()
            self._anchor_midi = None
            self._smooth_midi = 0.0
            self._unvoiced_run = 100
            self._voiced_state = False
            self._pending_leap = None
            self._mic_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
            self._ref_zi = signal.sosfilt_zi(self._bp_sos) * 0.0
            self.last_frame = PitchFrame(0.0, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0)

    @staticmethod
    def _echo_suppress_core(mic_win: np.ndarray, ref_hist: np.ndarray) -> Tuple[np.ndarray, float, float]:
        w = len(mic_win)
        m_len = len(ref_hist)
        if m_len < w or float(np.dot(ref_hist, ref_hist)) < 1e-10:
            return mic_win, 0.0, 1.0

        n_fft = 1 << (m_len + w - 1).bit_length()
        corr = np.fft.irfft(
            np.fft.rfft(mic_win[::-1], n=n_fft) * np.fft.rfft(ref_hist, n=n_fft),
            n=n_fft,
        )
        valid_lags = m_len - w + 1
        c_slice = corr[w - 1 : w - 1 + valid_lags]
        if len(c_slice) == 0:
            return mic_win, 0.0, 1.0

        best_idx = int(np.argmax(np.abs(c_slice)))
        aligned_ref = ref_hist[best_idx : best_idx + w]
        r_e = float(np.dot(aligned_ref, aligned_ref))
        m_e = float(np.dot(mic_win, mic_win))
        if r_e < 1e-10 or m_e < 1e-10:
            return mic_win, 0.0, 1.0

        rho = abs(float(c_slice[best_idx])) / math.sqrt(r_e * m_e)
        if rho <= 0.16:
            return mic_win, rho, 1.0

        m_rms = math.sqrt(m_e / w)
        cols = [
            ref_hist[best_idx + off : best_idx + off + w]
            for off in (-2, -1, 0, 1, 2)
            if 0 <= best_idx + off <= m_len - w
        ]
        if len(cols) >= 2:
            R = np.column_stack(cols)
            G = R.T @ R
            G[np.diag_indices_from(G)] += (1e-4 * r_e / len(cols)) + 1e-10
            try:
                h = np.linalg.solve(G, R.T @ mic_win)
                if float(np.dot(h, h)) <= 9.0:
                    cleaned = mic_win - (R @ h)
                    c_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
                    return cleaned, rho, c_rms / max(1e-12, m_rms)
            except np.linalg.LinAlgError:
                pass

        alpha = float(np.clip(float(c_slice[best_idx]) / r_e, -2.5, 2.5))
        cleaned = mic_win - alpha * aligned_ref
        c_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
        return cleaned, rho, c_rms / max(1e-12, m_rms)

    def _echo_suppress(self, mic_win: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
        cleaned, _, _ = self._echo_suppress_core(mic_win, ref_hist)
        return cleaned

    def _yin_candidates(self, x: np.ndarray) -> List[Tuple[float, float, float, float]]:
        xr = x[::-1]
        w = len(xr)
        tau_min = max(4, int(math.floor(self.sr / self.fmax_hz)))
        tau_max = min(w - 420, int(math.ceil(self.sr / self.fmin_hz)))
        target_n_int = 1024 if self.fmin_hz < 95.0 else 900
        n_int = min(target_n_int, w - tau_max - 1)
        if tau_max <= tau_min + 2 or n_int < 400:
            return []

        seg_len = n_int + tau_max + 1
        xf = xr[:seg_len] - np.mean(xr[:seg_len])
        n_fft = 1 << (seg_len + n_int - 1).bit_length()
        conv = np.fft.irfft(
            np.fft.rfft(xf[:n_int][::-1], n=n_fft) * np.fft.rfft(xf, n=n_fft),
            n=n_fft,
        )
        r = conv[n_int - 1 : n_int - 1 + tau_max + 1]

        csum = np.concatenate(([0.0], np.cumsum(xf * xf)))
        e1 = csum[n_int]
        taus = np.arange(tau_max + 1)
        d = np.maximum(0.0, e1 + (csum[taus + n_int] - csum[taus]) - 2.0 * r)

        cmndf = np.ones_like(d)
        idx = np.arange(1, len(d))
        cmndf[1:] = d[1:] * idx / np.maximum(np.cumsum(d[1:]), 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        is_min = (sub[1:-1] <= sub[:-2]) & (sub[1:-1] < sub[2:])
        ks = list(np.where(is_min)[0] + 1)
        gk = int(np.argmin(sub))
        if gk not in ks:
            ks.append(gk)
        ks = [int(k) for k in ks if sub[k] < 0.42]
        if not ks:
            return []

        ks.sort(key=lambda k: sub[k])
        ks = sorted(ks[:10])

        cands: List[Tuple[float, float, float, float]] = []
        for k in ks:
            tau = tau_min + k
            if 1 <= tau < len(d) - 1:
                s0, s1, s2 = d[tau - 1], d[tau], d[tau + 1]
                den = 2.0 * (s0 - 2.0 * s1 + s2)
                if den > 1e-12:
                    tau_f = tau + float(np.clip((s0 - s2) / den, -0.5, 0.5))
                else:
                    c0, c1, c2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
                    cden = 2.0 * (c0 - 2.0 * c1 + c2)
                    tau_f = tau + (float(np.clip((c0 - c2) / cden, -0.5, 0.5)) if abs(cden) > 1e-12 else 0.0)
            else:
                tau_f = float(tau)
            f0 = self.sr / max(1.0, tau_f)
            if self.fmin_hz * 0.96 <= f0 <= self.fmax_hz * 1.04:
                cands.append((tau_f, f0, freq_to_midi(f0), float(cmndf[tau])))
        return cands

    def _select_best_candidate(
        self,
        cands: List[Tuple[float, float, float, float]],
    ) -> Optional[Tuple[float, float, float, float]]:
        if not cands:
            return None
        best_c: Optional[Tuple[float, float, float, float]] = None
        best_cost = 1e9
        for tau_f, f0, midi, cm in cands:
            cost = cm
            is_subharmonic_mult = False
            is_harmonic_overtone = False

            for t_other, _, _, cm_other in cands:
                if t_other < tau_f * 0.68:
                    ratio = tau_f / t_other
                    k_int = round(ratio)
                    if k_int >= 2 and abs(ratio - k_int) <= 0.06 * k_int:
                        if k_int == 2:
                            if cm_other <= max(0.08, cm + 0.025) and not (
                                cm < 0.45 * cm_other and (cm_other - cm) > 0.022
                            ):
                                is_subharmonic_mult = True
                        else:
                            if cm_other <= 0.12 or cm_other <= cm + 0.04:
                                is_subharmonic_mult = True
                elif t_other > tau_f * 1.35:
                    ratio = t_other / tau_f
                    k_int = round(ratio)
                    if k_int == 2 and abs(ratio - 2.0) <= 0.08:
                        if cm_other < 0.45 * cm and (cm - cm_other) > 0.022:
                            is_harmonic_overtone = True

            if is_subharmonic_mult:
                cost += 0.16
            if is_harmonic_overtone:
                cost += 0.16

            if self._anchor_midi is not None and self._unvoiced_run <= 12:
                dist = abs(midi - self._anchor_midi)
                if dist <= 4.0:
                    cost += 0.002 * dist
                elif dist <= 9.0:
                    cost += 0.015
                elif abs(dist - 12.0) < 1.3:
                    if midi > self._anchor_midi and cm < 0.055 and not is_harmonic_overtone:
                        cost += 0.020
                    else:
                        cost += 0.120
                else:
                    cost += 0.030

            if cost < best_cost:
                best_cost = cost
                best_c = (tau_f, f0, midi, cm)
        return best_c

    def _yin_core(self, x: np.ndarray) -> Tuple[float, float]:
        cands = self._yin_candidates(x)
        best = self._select_best_candidate(cands)
        if best is None:
            return 0.0, 0.0
        _, f0, _, cm = best
        if cm >= 0.30:
            return 0.0, 0.0
        return f0, float(np.clip(1.0 - cm, 0.0, 1.0))

    def _estimate_vibrato(self, t: float, midi: float) -> Tuple[float, float, float]:
        if self._vib_history and (
            t < self._vib_history[-1][0]
            or (t - self._vib_history[-1][0]) > 0.14
            or abs(midi - self._vib_history[-1][1]) > 0.75
        ):
            self._vib_history.clear()

        self._vib_history.append((t, midi))
        while self._vib_history and (t - self._vib_history[0][0]) > 0.48:
            self._vib_history.popleft()
        if len(self._vib_history) < 20:
            return 0.0, 0.0, midi

        ts = np.array([v[0] for v in self._vib_history], dtype=np.float64)
        vals = np.array([v[1] for v in self._vib_history], dtype=np.float64)
        dur = float(ts[-1] - ts[0])
        center = float(np.mean(vals))
        if dur < 0.28 or np.ptp(vals) > 1.75:
            return 0.0, 0.0, center

        t_rel = ts - np.mean(ts)
        denom = float(np.dot(t_rel, t_rel))
        slope = float(np.dot(t_rel, vals - center) / denom) if denom > 1e-9 else 0.0
        detrended = (vals - (center + slope * t_rel)) * 100.0

        depth = float(0.5 * (np.percentile(detrended, 92) - np.percentile(detrended, 8)))
        if depth < 10.0 or depth > 95.0:
            return 0.0, 0.0, center
        if np.min(detrended) > -8.0 or np.max(detrended) < 8.0:
            return 0.0, 0.0, center

        z_times: List[float] = []
        for k in range(len(detrended) - 1):
            d0, d1 = detrended[k], detrended[k + 1]
            if (d0 < 0.0 <= d1) or (d0 >= 0.0 > d1):
                frac = abs(d0) / max(1e-9, abs(d0) + abs(d1))
                z_times.append(float(ts[k] + frac * (ts[k + 1] - ts[k])))

        if len(z_times) < 4:
            return 0.0, 0.0, center
        span_z = z_times[-1] - z_times[0]
        if span_z < 0.20:
            return 0.0, 0.0, center

        rate_hz = (0.5 * (len(z_times) - 1)) / span_z
        if 3.2 <= rate_hz <= 8.5:
            i0 = int(np.searchsorted(ts, z_times[0]))
            i1 = int(np.searchsorted(ts, z_times[-1]))
            cyc_center = float(np.mean(vals[i0:i1])) if (i1 - i0) >= 6 else center
            return rate_hz, depth, cyc_center
        return 0.0, 0.0, center

    def _on_unvoiced(self) -> None:
        self._voiced_state = False
        self._unvoiced_run += 1
        self._pending_leap = None
        if self._unvoiced_run > 12:
            self._anchor_midi = None
            self._smooth_midi = 0.0
            self._recent_midis.clear()
            self._vib_history.clear()

    def process_block(
        self,
        mic_block: np.ndarray,
        ref_block: Optional[np.ndarray],
        t: float,
    ) -> PitchFrame:
        with self._lock:
            m_in = np.asarray(mic_block, dtype=np.float64).ravel()
            n = len(m_in)
            if n == 0:
                return self.last_frame

            m_bp, self._mic_zi = signal.sosfilt(self._bp_sos, m_in, zi=self._mic_zi)

            if ref_block is not None and len(ref_block) > 0:
                r_in = np.asarray(ref_block, dtype=np.float64).ravel()
                if len(r_in) != n:
                    r_in = np.resize(r_in, n)
                r_bp, self._ref_zi = signal.sosfilt(self._bp_sos, r_in, zi=self._ref_zi)
            else:
                r_bp = np.zeros(n, dtype=np.float64)

            if n >= len(self._mic_ring):
                self._mic_ring[:] = m_bp[-len(self._mic_ring):]
            else:
                self._mic_ring[:-n] = self._mic_ring[n:]
                self._mic_ring[-n:] = m_bp

            if n >= len(self._ref_ring):
                self._ref_ring[:] = r_bp[-len(self._ref_ring):]
            else:
                self._ref_ring[:-n] = self._ref_ring[n:]
                self._ref_ring[-n:] = r_bp

            mic_rms = float(np.sqrt(np.mean(self._mic_ring * self._mic_ring)))
            ref_rms_cur = float(np.sqrt(np.mean(self._ref_ring[-len(self._mic_ring):] ** 2)))
            decay = math.exp(-n / (0.090 * self.sr))
            self._ref_rms_env = max(ref_rms_cur, self._ref_rms_env * decay)

            noise_gate = max(0.0032, self.noise_floor_rms * 2.2)
            if mic_rms < noise_gate:
                self._on_unvoiced()
                pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, False, 0.0)
                self.last_frame = pf
                return pf

            if self.speaker_safe and self._ref_rms_env > 1e-5:
                bleed_thresh = self.bleed_ratio * self._ref_rms_env
                if self.enable_echo_suppress:
                    cleaned, rho, res_ratio = self._echo_suppress_core(self._mic_ring, self._ref_ring)
                    clean_rms = float(np.sqrt(np.mean(cleaned * cleaned)))
                    if (
                        clean_rms < noise_gate
                        or (rho > 0.65 and res_ratio < 0.30 and clean_rms < bleed_thresh)
                        or (clean_rms < 0.55 * bleed_thresh and mic_rms < bleed_thresh)
                    ):
                        self._on_unvoiced()
                        pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True, 0.0)
                        self.last_frame = pf
                        return pf
                else:
                    if mic_rms < bleed_thresh:
                        self._on_unvoiced()
                        pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, True, 0.0)
                        self.last_frame = pf
                        return pf
                    cleaned = self._mic_ring
            else:
                cleaned = self._mic_ring

            cands = self._yin_candidates(cleaned)
            best = self._select_best_candidate(cands)
            if best is None:
                self._on_unvoiced()
                pf = PitchFrame(t, False, 0.0, 0.0, 0.0, mic_rms, 0.0, 0.0, False, 0.0)
                self.last_frame = pf
                return pf

            _, f0, raw_midi, cm = best
            enter_thresh = float(np.clip(self.yin_thresh + 0.085, 0.18, 0.26))
            hold_thresh = float(np.clip(enter_thresh + 0.08, 0.25, 0.34))
            thresh = hold_thresh if self._voiced_state else enter_thresh
            conf = float(np.clip(1.0 - cm, 0.0, 1.0))

            if cm > thresh:
                self._on_unvoiced()
                pf = PitchFrame(t, False, 0.0, 0.0, conf, mic_rms, 0.0, 0.0, False, 0.0)
                self.last_frame = pf
                return pf

            if (
                self._voiced_state
                and self._anchor_midi is not None
                and abs(raw_midi - self._anchor_midi) > 6.5
                and cm > 0.10
            ):
                if self._pending_leap is not None and abs(raw_midi - self._pending_leap[0]) < 1.5:
                    self._pending_leap = None
                else:
                    self._pending_leap = (raw_midi, f0)
                    raw_midi = self._anchor_midi
                    f0 = midi_to_freq(raw_midi)
            else:
                self._pending_leap = None

            if self._voiced_state and self._smooth_midi > 1.0 and abs(raw_midi - self._smooth_midi) < 0.30:
                midi_out = 0.78 * raw_midi + 0.22 * self._smooth_midi
                f0 = midi_to_freq(midi_out)
            else:
                midi_out = raw_midi

            self._voiced_state = True
            self._unvoiced_run = 0
            self._anchor_midi = midi_out
            self._smooth_midi = midi_out
            self._recent_midis.append(midi_out)

            vib_hz, vib_cents, vib_center = self._estimate_vibrato(t, midi_out)
            pf = PitchFrame(
                t, True, f0, midi_out, conf, mic_rms,
                vib_hz, vib_cents, False, vib_center,
            )
            self.last_frame = pf
            return pf


# ==============================================================================
# 5. REAL-TIME PERFORMANCE SCORING & TELEMETRY ENGINE
# ==============================================================================

@dataclass
class TrailPoint:
    t: float
    sung_midi: float
    target_midi: Optional[float]
    cents_err: float
    tier: str
    octave_shift: int


@dataclass
class FloatingFeedback:
    t_created: float
    text: str
    midi: float
    tier: str


@dataclass
class SectionStat:
    sec_idx: int
    name: str
    frames_scored: int = 0
    frames_hit: int = 0
    abs_cents_sum: float = 0.0

    @property
    def accuracy_pct(self) -> float:
        return 100.0 * self.frames_hit / max(1, self.frames_scored)


class VocalPerformanceTracker:
    def __init__(self, song: VocalSong, octave_free: bool = True) -> None:
        self._lock = threading.RLock()
        self.song = song
        self.octave_free = octave_free

        self.trail: Deque[TrailPoint] = deque(maxlen=420)
        self.popups: Deque[FloatingFeedback] = deque(maxlen=12)

        self.total_score: int = 0
        self.combo: int = 0
        self.best_combo: int = 0
        self.frames_voiced_on_target: int = 0
        self.frames_hit: int = 0
        self.frames_perfect: int = 0
        self.abs_cents_sum: float = 0.0
        self.cent_history: Deque[float] = deque(maxlen=45)
        self._stab_count: int = 0
        self._stab_mean: float = 0.0
        self._stab_m2: float = 0.0

        self.vibrato_hits: int = 0
        self.last_vibrato_hz: float = 0.0
        self.last_vibrato_cents: float = 0.0
        self._last_vib_t: float = -10.0

        self.section_stats: List[SectionStat] = [
            SectionStat(sec_idx=s.sec_idx, name=s.name) for s in song.sections
        ]
        self._last_popup_t: float = -10.0
        self._last_eval_note_idx: int = -1
        self._note_frames: Dict[int, Tuple[int, int]] = {}

    def set_octave_free(self, enabled: bool) -> None:
        with self._lock:
            self.octave_free = bool(enabled)

    def reset(self) -> None:
        with self._lock:
            self.trail.clear()
            self.popups.clear()
            self.total_score = 0
            self.combo = 0
            self.best_combo = 0
            self.frames_voiced_on_target = 0
            self.frames_hit = 0
            self.frames_perfect = 0
            self.abs_cents_sum = 0.0
            self.cent_history.clear()
            self._stab_count = 0
            self._stab_mean = 0.0
            self._stab_m2 = 0.0
            self.vibrato_hits = 0
            self.last_vibrato_hz = 0.0
            self.last_vibrato_cents = 0.0
            self._last_vib_t = -10.0
            self.section_stats = [
                SectionStat(sec_idx=s.sec_idx, name=s.name) for s in self.song.sections
            ]
            self._last_popup_t = -10.0
            self._last_eval_note_idx = -1
            self._note_frames.clear()

    def on_seek(self, t_sec: float) -> None:
        with self._lock:
            while self.trail and self.trail[-1].t > t_sec + 0.02:
                self.trail.pop()
            kept_pops = [p for p in self.popups if p.t_created <= t_sec + 0.02]
            self.popups.clear()
            self.popups.extend(kept_pops)
            self._last_popup_t = -10.0
            self._last_eval_note_idx = -1
            self._last_vib_t = -10.0
            self.last_vibrato_hz = 0.0
            self.last_vibrato_cents = 0.0

    def on_transpose(self, delta_st: int) -> None:
        with self._lock:
            self._last_eval_note_idx = -1
            if delta_st != 0 and not self.octave_free:
                shifted = [
                    TrailPoint(
                        tp.t,
                        tp.sung_midi,
                        (tp.target_midi + delta_st) if tp.target_midi is not None else None,
                        tp.cents_err,
                        tp.tier,
                        tp.octave_shift,
                    )
                    for tp in self.trail
                ]
                self.trail.clear()
                self.trail.extend(shifted)

    def active_note_at(self, t: float) -> Optional[VocalNote]:
        with self._lock:
            notes = self.song.notes
            if not notes:
                return None
            idx = bisect.bisect_right(self.song.note_t0s, t) - 1
            if 0 <= idx < len(notes):
                vn = notes[idx]
                if vn.t0 <= t <= vn.t1:
                    return vn
            if idx + 1 < len(notes):
                nxt = notes[idx + 1]
                if (nxt.t0 - 0.03) <= t <= nxt.t1:
                    return nxt
            if 0 <= idx < len(notes):
                vn = notes[idx]
                if (vn.t0 - 0.03) <= t <= (vn.t1 + 0.04):
                    return vn
            return None

    def active_bar_at(self, t: float) -> Optional[VocalBar]:
        with self._lock:
            if t < self.song.ci_end_s or not self.song.bars:
                return None
            b_idx = max(0, min(len(self.song.bars) - 1, bisect.bisect_right(self.song.bar_t0s, t) - 1))
            return self.song.bars[b_idx]

    def active_slot_at(self, t: float) -> Optional[ChordSlot]:
        with self._lock:
            if not self.song.slots:
                return None
            s_idx = max(0, min(len(self.song.slots) - 1, bisect.bisect_right(self.song.slot_t0s, t) - 1))
            return self.song.slots[s_idx]

    @staticmethod
    def _expected_target_midi(vn: VocalNote, t: float) -> float:
        if vn.slide_to_midi is not None and vn.dur_s > 0.05:
            u = float(np.clip((t - vn.t0) / vn.dur_s, 0.0, 1.0))
            u_sm = 0.5 * (1.0 - math.cos(math.pi * u))
            return vn.midi + (vn.slide_to_midi - vn.midi) * u_sm
        return vn.midi

    @staticmethod
    def _tier_for_cents(abs_c: float) -> Tuple[str, int]:
        if abs_c <= 18.0:
            return "perfect", 26
        if abs_c <= 38.0:
            return "great", 18
        if abs_c <= 65.0:
            return "close", 8
        return "off", 0

    def _update_vibrato_telemetry(self, pf: PitchFrame) -> None:
        if pf.vib_hz > 0.0:
            self.last_vibrato_hz = pf.vib_hz
            self.last_vibrato_cents = pf.vib_cents
            self._last_vib_t = pf.t
        elif pf.t < self._last_vib_t or (pf.t - self._last_vib_t) > 0.25:
            self.last_vibrato_hz = 0.0
            self.last_vibrato_cents = 0.0

    def evaluate_only(self, pf: PitchFrame) -> Dict[str, Any]:
        with self._lock:
            t = pf.t
            self._update_vibrato_telemetry(pf)
            bar = self.active_bar_at(t)
            slot = self.active_slot_at(t)
            vn = self.active_note_at(t)

            if not pf.voiced:
                return {
                    "target_note": vn,
                    "target_midi": self._expected_target_midi(vn, t) if vn else None,
                    "cents_err": 0.0,
                    "tier": "unvoiced",
                    "effective_midi": 0.0,
                    "raw_midi": 0.0,
                    "octave_shift": 0,
                    "improv_role": "",
                }

            use_vib_center = (
                pf.vib_hz > 0.0
                and pf.center_midi > 1.0
                and abs(pf.center_midi - pf.midi) <= 0.70
            )
            score_midi = pf.center_midi if use_vib_center else pf.midi
            if vn is not None:
                tgt_m = self._expected_target_midi(vn, t)
                cents_err, eff_m, oct_shift = evaluate_pitch_error(pf.midi, tgt_m, self.octave_free)
                score_err, _, _ = evaluate_pitch_error(score_midi, tgt_m, self.octave_free)
                tier, _ = self._tier_for_cents(abs(score_err))
                return {
                    "target_note": vn,
                    "target_midi": tgt_m,
                    "cents_err": cents_err,
                    "tier": tier,
                    "effective_midi": eff_m,
                    "raw_midi": pf.midi,
                    "octave_shift": oct_shift,
                    "improv_role": "",
                }

            if bar is not None and bar.solo_mode == "improv_zone" and slot is not None:
                sec = self.song.sections[bar.sec_idx]
                cdef = self.song.chords[slot.chord_name]
                nearest_pc = int(round(score_midi)) % 12
                cents_to_semi = (pf.midi - round(pf.midi)) * 100.0
                abs_c = abs((score_midi - round(score_midi)) * 100.0)
                if nearest_pc == cdef.root_pc and abs_c <= 42.0:
                    role_label, tier = "ROOT!", "perfect"
                elif nearest_pc in cdef.triad_pcs and abs_c <= 42.0:
                    role_label, tier = "3RD / 5TH!", "perfect"
                elif nearest_pc in cdef.color_pcs and abs_c <= 42.0:
                    role_label, tier = "COLOR TONE!", "great"
                elif nearest_pc in sec.scale_pcs and abs_c <= 42.0:
                    role_label, tier = "IN SCALE!", "great"
                elif abs_c <= 65.0 and nearest_pc in sec.scale_pcs:
                    role_label, tier = "CLOSE", "close"
                else:
                    role_label, tier = "OUT OF KEY", "off"
                return {
                    "target_note": None,
                    "target_midi": float(round(pf.midi)),
                    "cents_err": cents_to_semi,
                    "tier": tier,
                    "effective_midi": pf.midi,
                    "raw_midi": pf.midi,
                    "octave_shift": 0,
                    "improv_role": role_label,
                }

            return {
                "target_note": None,
                "target_midi": None,
                "cents_err": 0.0,
                "tier": "great",
                "effective_midi": pf.midi,
                "raw_midi": pf.midi,
                "octave_shift": 0,
                "improv_role": "",
            }

    def _flush_note_popup(self, t: float, cur_note_idx: int) -> None:
        if cur_note_idx != self._last_eval_note_idx:
            if 0 <= self._last_eval_note_idx < len(self.song.notes):
                prev_tot, prev_hit = self._note_frames.get(self._last_eval_note_idx, (0, 0))
                if prev_tot >= 4 and (prev_hit / prev_tot) >= 0.65 and (t - self._last_popup_t) > 0.42:
                    msg = "LOCKED!" if (prev_hit / prev_tot) >= 0.85 else "GREAT!"
                    prev_m = self.song.notes[self._last_eval_note_idx].midi
                    self.popups.append(FloatingFeedback(t, msg, prev_m + 1.5, "perfect"))
                    self._last_popup_t = t
            self._last_eval_note_idx = cur_note_idx

    def _record_stability(self, cents_err: float) -> None:
        self.cent_history.append(cents_err)
        self._stab_count += 1
        delta = cents_err - self._stab_mean
        self._stab_mean += delta / self._stab_count
        delta2 = cents_err - self._stab_mean
        self._stab_m2 += delta * delta2

    def update(self, pf: PitchFrame) -> Dict[str, Any]:
        with self._lock:
            t = pf.t
            if self.trail and t < self.trail[-1].t - 0.12:
                self.on_seek(t)

            self._update_vibrato_telemetry(pf)
            bar = self.active_bar_at(t)
            slot = self.active_slot_at(t)
            vn = self.active_note_at(t)

            self._flush_note_popup(t, vn.note_idx if vn is not None else -1)

            is_improv = (bar is not None and bar.solo_mode == "improv_zone" and vn is None)

            if not pf.voiced:
                self.trail.append(TrailPoint(t, 0.0, vn.midi if vn else None, 0.0, "unvoiced", 0))
                return {
                    "target_note": vn,
                    "target_midi": self._expected_target_midi(vn, t) if vn else None,
                    "cents_err": 0.0,
                    "tier": "unvoiced",
                    "effective_midi": 0.0,
                    "raw_midi": 0.0,
                    "octave_shift": 0,
                    "improv_role": "",
                }

            if pf.vib_hz > 0.0:
                self.vibrato_hits += 1

            use_vib_center = (
                pf.vib_hz > 0.0
                and pf.center_midi > 1.0
                and abs(pf.center_midi - pf.midi) <= 0.70
            )
            score_midi = pf.center_midi if use_vib_center else pf.midi

            if vn is not None:
                tgt_m = self._expected_target_midi(vn, t)
                in_onset_grace = (t - vn.t0) < 0.095 or (vn.t1 - t) < 0.035
                cents_err, eff_m, oct_shift = evaluate_pitch_error(pf.midi, tgt_m, self.octave_free)
                score_cents_err, _, _ = evaluate_pitch_error(score_midi, tgt_m, self.octave_free)
                abs_c = abs(score_cents_err)
                tier, pts = self._tier_for_cents(abs_c)

                self.trail.append(TrailPoint(t, eff_m, tgt_m, cents_err, tier, oct_shift))

                if not in_onset_grace:
                    self.frames_voiced_on_target += 1
                    self.abs_cents_sum += abs_c
                    self._record_stability(score_cents_err)
                    st = self.section_stats[vn.sec_idx]
                    st.frames_scored += 1
                    st.abs_cents_sum += abs_c

                    nt_tot, nt_hit = self._note_frames.get(vn.note_idx, (0, 0))
                    if tier in ("perfect", "great"):
                        self.frames_hit += 1
                        if tier == "perfect":
                            self.frames_perfect += 1
                        st.frames_hit += 1
                        nt_hit += 1
                        self.combo += 1
                        self.best_combo = max(self.best_combo, self.combo)
                        mult = 1 + min(4, self.combo // 15)
                        vib_bonus = 8 if (vn.art == "vibrato" and pf.vib_hz > 0.0) else 0
                        self.total_score += (pts + vib_bonus) * mult
                    elif tier == "close":
                        self.combo = max(0, self.combo)
                        self.total_score += pts
                    else:
                        self.combo = 0
                    self._note_frames[vn.note_idx] = (nt_tot + 1, nt_hit)

                return {
                    "target_note": vn,
                    "target_midi": tgt_m,
                    "cents_err": cents_err,
                    "tier": tier,
                    "effective_midi": eff_m,
                    "raw_midi": pf.midi,
                    "octave_shift": oct_shift,
                    "improv_role": "",
                }

            if is_improv and slot is not None and bar is not None:
                sec = self.song.sections[bar.sec_idx]
                cdef = self.song.chords[slot.chord_name]
                nearest_pc = int(round(score_midi)) % 12
                cents_to_semi = (pf.midi - round(pf.midi)) * 100.0
                score_cents = (score_midi - round(score_midi)) * 100.0
                abs_c = abs(score_cents)

                if nearest_pc == cdef.root_pc and abs_c <= 42.0:
                    role_label, tier = "ROOT!", "perfect"
                elif nearest_pc in cdef.triad_pcs and abs_c <= 42.0:
                    role_label, tier = "3RD / 5TH!", "perfect"
                elif nearest_pc in cdef.color_pcs and abs_c <= 42.0:
                    role_label, tier = "COLOR TONE!", "great"
                elif nearest_pc in sec.scale_pcs and abs_c <= 42.0:
                    role_label, tier = "IN SCALE!", "great"
                elif abs_c <= 65.0 and nearest_pc in sec.scale_pcs:
                    role_label, tier = "CLOSE", "close"
                else:
                    role_label, tier = "OUT OF KEY", "off"

                self.trail.append(TrailPoint(t, pf.midi, round(pf.midi), cents_to_semi, tier, 0))
                self.frames_voiced_on_target += 1
                self.abs_cents_sum += abs_c
                self._record_stability(score_cents)
                st = self.section_stats[bar.sec_idx]
                st.frames_scored += 1
                st.abs_cents_sum += abs_c
                if tier in ("perfect", "great"):
                    self.frames_hit += 1
                    st.frames_hit += 1
                    self.combo += 1
                    self.best_combo = max(self.best_combo, self.combo)
                    self.total_score += 24 if tier == "perfect" else 16
                    if (t - self._last_popup_t) > 0.65:
                        self.popups.append(FloatingFeedback(t, role_label, pf.midi + 1.5, tier))
                        self._last_popup_t = t
                else:
                    self.combo = 0

                return {
                    "target_note": None,
                    "target_midi": float(round(pf.midi)),
                    "cents_err": cents_to_semi,
                    "tier": tier,
                    "effective_midi": pf.midi,
                    "raw_midi": pf.midi,
                    "octave_shift": 0,
                    "improv_role": role_label,
                }

            self.trail.append(TrailPoint(t, pf.midi, None, 0.0, "great", 0))
            return {
                "target_note": None,
                "target_midi": None,
                "cents_err": 0.0,
                "tier": "great",
                "effective_midi": pf.midi,
                "raw_midi": pf.midi,
                "octave_shift": 0,
                "improv_role": "",
            }

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            acc = 100.0 * self.frames_hit / max(1, self.frames_voiced_on_target)
            mean_c = self.abs_cents_sum / max(1, self.frames_voiced_on_target)
            if self._stab_count >= 5:
                std_c = math.sqrt(max(0.0, self._stab_m2 / self._stab_count))
                stab = 100.0 * max(0.0, 1.0 - std_c / 50.0)
            else:
                cent_list = list(self.cent_history)
                stab = (
                    100.0 * max(0.0, 1.0 - float(np.std(cent_list)) / 50.0)
                    if len(cent_list) >= 5
                    else 85.0
                )
            if self.frames_voiced_on_target < 10:
                grade = "N/A"
            elif acc >= 94.0:
                grade = "S+"
            elif acc >= 88.0:
                grade = "S"
            elif acc >= 78.0:
                grade = "A"
            elif acc >= 66.0:
                grade = "B"
            elif acc >= 52.0:
                grade = "C"
            else:
                grade = "D"
            return {
                "score": self.total_score,
                "accuracy_pct": acc,
                "mean_abs_cents": mean_c,
                "stability_pct": stab,
                "best_combo": self.best_combo,
                "grade": grade,
                "vibrato_hits": self.vibrato_hits,
                "sections": [
                    {"name": st.name, "accuracy_pct": st.accuracy_pct, "scored": st.frames_scored}
                    for st in self.section_stats
                    if st.frames_scored > 0
                ],
            }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "trail": list(self.trail),
                "popups": list(self.popups),
                "summary": self.summary(),
                "total_score": self.total_score,
                "combo": self.combo,
                "last_vibrato_hz": self.last_vibrato_hz,
                "last_vibrato_cents": self.last_vibrato_cents,
            }


# ==============================================================================
# 6. FULL-DUPLEX AUDIO SESSION (STREAMING ENGINE + RING BUFFER)
# ==============================================================================

class AudioSession:
    def __init__(
        self,
        song: VocalSong,
        backing_audio: Optional[np.ndarray],
        pitch_tracker: YinPitchTracker,
        perf_tracker: VocalPerformanceTracker,
        *,
        backing_engine: Optional[RealtimeBackingEngine] = None,
        backing_gain: float = 0.55,
        demo_mode: bool = False,
        demo_skill: float = 0.88,
        sr: int = SR,
    ) -> None:
        self.song = song
        self.backing_engine = backing_engine
        self.backing_audio = (
            DSP.ensure_stereo(backing_audio)
            if backing_audio is not None
            else np.zeros((0, 2), dtype=np.float32)
        )
        self.pitch_tracker = pitch_tracker
        self.perf_tracker = perf_tracker
        self.backing_gain = float(np.clip(backing_gain, 0.0, 1.5))
        self.demo_mode = demo_mode
        self.demo_skill = float(np.clip(demo_skill, 0.2, 1.0))
        self.sr = sr

        self._lock = threading.Lock()
        self._acc_lock = threading.Lock()
        self._cal_lock = threading.Lock()
        self._eval_lock = threading.Lock()
        self.play_idx: int = 0
        self._prod_idx: int = 0
        self._stream_gen: int = 0
        self.paused: bool = False
        self.finished: bool = False
        self.loop_range: Optional[Tuple[int, int]] = None

        self._out_fifo: Deque[Tuple[np.ndarray, int]] = deque(maxlen=16)
        self._prod_thread: Optional[threading.Thread] = None

        self._preview_buf: Optional[np.ndarray] = None
        self._preview_idx: int = 0
        self._preview_active: bool = False

        self._stream: Any = None
        self._out_stream: Any = None
        self._in_stream: Any = None
        self._sim_thread: Optional[threading.Thread] = None
        self._running: bool = False
        self.backend_name: str = "Simulated Demo"
        self.last_eval: Dict[str, Any] = {
            "target_note": None, "target_midi": None, "cents_err": 0.0,
            "tier": "unvoiced", "effective_midi": 0.0, "raw_midi": 0.0,
            "octave_shift": 0, "improv_role": "",
        }

        self._mic_acc = np.zeros(0, dtype=np.float32)
        self._ref_acc = np.zeros(0, dtype=np.float32)
        self._acc_start_idx: int = 0
        self._cal_active: bool = False
        self._cal_mode: str = ""
        self._cal_mic_samples: List[np.ndarray] = []
        self._cal_ref_samples: List[np.ndarray] = []

        self._split_ref_buf = np.zeros(0, dtype=np.float32)
        self._split_ref_idx: int = 0
        self._rng = np.random.default_rng(77)
        self._demo_phase: float = 0.0

    @property
    def current_time_s(self) -> float:
        with self._lock:
            return self.play_idx / float(self.sr)

    def _total_samples(self) -> int:
        if self.backing_engine is not None:
            return max(1, int(self.backing_engine.total_samples))
        return max(1, len(self.backing_audio))

    def get_last_eval(self) -> Dict[str, Any]:
        with self._eval_lock:
            return dict(self.last_eval)

    def _clear_audio_accumulators(self, idx_hint: int = 0) -> None:
        with self._acc_lock:
            self._mic_acc = np.zeros(0, dtype=np.float32)
            self._ref_acc = np.zeros(0, dtype=np.float32)
            self._acc_start_idx = int(idx_hint)

    def reset_stream_buffer(self, reset_pos: bool = False) -> None:
        with self._lock:
            self._stream_gen += 1
            self._out_fifo.clear()
            self._split_ref_buf = np.zeros(0, dtype=np.float32)
            if reset_pos:
                self.play_idx = 0
                self.finished = False
                self.loop_range = None
            n_tot = self._total_samples()
            self.play_idx = min(self.play_idx, max(0, n_tot - 1))
            self._prod_idx = self.play_idx
            self._split_ref_idx = self.play_idx
            if self.backing_engine is not None:
                self.backing_engine.seek(self.play_idx, keep_tails=not reset_pos)
            self._clear_audio_accumulators(self.play_idx)

    def set_backing_engine(self, new_song: VocalSong, engine: RealtimeBackingEngine, reset_pos: bool = False) -> None:
        with self._lock:
            self.song = new_song
            self.backing_engine = engine
            self._stream_gen += 1
            self._out_fifo.clear()
            self._split_ref_buf = np.zeros(0, dtype=np.float32)
            if reset_pos:
                self.play_idx = 0
                self.finished = False
                self.loop_range = None
                self._prod_idx = 0
                self._split_ref_idx = 0
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song
                    self.perf_tracker.reset()
                self.pitch_tracker.reset_buffers()
                engine.seek(0, keep_tails=False)
                self._clear_audio_accumulators(0)
            else:
                self.play_idx = min(self.play_idx, max(0, engine.total_samples - 1))
                self._prod_idx = self.play_idx
                self._split_ref_idx = self.play_idx
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song
                engine.seek(self.play_idx, keep_tails=True)
                self._clear_audio_accumulators(self.play_idx)

    def set_backing_audio(self, new_song: VocalSong, new_audio: np.ndarray, reset_pos: bool = False) -> None:
        with self._lock:
            self.song = new_song
            self.backing_engine = None
            self.backing_audio = DSP.ensure_stereo(new_audio)
            self._stream_gen += 1
            self._out_fifo.clear()
            self._split_ref_buf = np.zeros(0, dtype=np.float32)
            if reset_pos:
                self.play_idx = 0
                self.finished = False
                self.loop_range = None
                self._prod_idx = 0
                self._split_ref_idx = 0
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song
                    self.perf_tracker.reset()
                self.pitch_tracker.reset_buffers()
                self._clear_audio_accumulators(0)
            else:
                self.play_idx = min(self.play_idx, max(0, len(self.backing_audio) - 1))
                self._prod_idx = self.play_idx
                self._split_ref_idx = self.play_idx
                with self.perf_tracker._lock:
                    self.perf_tracker.song = new_song
                self._clear_audio_accumulators(self.play_idx)

    def set_loop_range(self, loop_range: Optional[Tuple[int, int]]) -> None:
        with self._lock:
            self.loop_range = loop_range
            self._stream_gen += 1
            self._out_fifo.clear()
            self._prod_idx = self.play_idx
            if self.backing_engine is not None:
                self.backing_engine.seek(self.play_idx, keep_tails=True)

    def seek(self, t_sec: float) -> None:
        with self._lock:
            n_tot = self._total_samples()
            self.play_idx = int(np.clip(round(t_sec * self.sr), 0, max(0, n_tot - 1)))
            self._prod_idx = self.play_idx
            self._stream_gen += 1
            self._out_fifo.clear()
            self.finished = False
            self._split_ref_buf = np.zeros(0, dtype=np.float32)
            self._split_ref_idx = self.play_idx
            new_t = self.play_idx / float(self.sr)
            self.pitch_tracker.reset_buffers()
            if self.backing_engine is not None:
                self.backing_engine.seek(self.play_idx, keep_tails=False)
            self.perf_tracker.on_seek(new_t)
            self._clear_audio_accumulators(self.play_idx)

    def toggle_pause(self) -> bool:
        with self._lock:
            self.paused = not self.paused
            return self.paused

    def play_preview(self, preview_audio: np.ndarray) -> None:
        with self._lock:
            self._preview_buf = DSP.ensure_stereo(preview_audio)
            self._preview_idx = 0
            self._preview_active = True

    def _enqueue_split_ref(self, ref_mono: np.ndarray, idx0: int) -> None:
        with self._lock:
            if len(self._split_ref_buf) == 0:
                self._split_ref_idx = idx0
            self._split_ref_buf = np.concatenate((self._split_ref_buf, ref_mono))
            max_keep = max(4096, self.sr // 2)
            if len(self._split_ref_buf) > max_keep:
                drop = len(self._split_ref_buf) - max_keep
                self._split_ref_buf = self._split_ref_buf[drop:]
                self._split_ref_idx += drop

    def _dequeue_split_ref(self, frames: int) -> Tuple[np.ndarray, int]:
        with self._lock:
            avail = len(self._split_ref_buf)
            if avail >= frames:
                r_buf = self._split_ref_buf[:frames]
                r_idx = self._split_ref_idx
                self._split_ref_buf = self._split_ref_buf[frames:]
                self._split_ref_idx += frames
                return r_buf, r_idx
            if avail > 0:
                r_buf = np.concatenate((self._split_ref_buf, np.zeros(frames - avail, dtype=np.float32)))
                r_idx = self._split_ref_idx
                self._split_ref_buf = np.zeros(0, dtype=np.float32)
                self._split_ref_idx += avail
                return r_buf, r_idx
            return np.zeros(frames, dtype=np.float32), self.play_idx

    def _render_engine_slice(
        self,
        engine: RealtimeBackingEngine,
        start_idx: int,
        frames: int,
        loop_range: Optional[Tuple[int, int]],
        gain: float,
    ) -> Tuple[np.ndarray, int, bool]:
        """Render `frames` from `engine` handling loop wraps and EOF."""
        n_tot = max(1, int(engine.total_samples))
        if loop_range is not None:
            l0 = max(0, min(loop_range[0], n_tot - 1))
            l1 = max(l0 + 1, min(loop_range[1], n_tot))
            pos = start_idx
            if pos < l0 or pos >= l1:
                pos = l0
                engine.seek(l0, keep_tails=True)
            out = np.zeros((frames, 2), dtype=np.float32)
            filled = 0
            while filled < frames:
                take = min(frames - filled, l1 - pos)
                if take <= 0:
                    pos = l0
                    engine.seek(l0, keep_tails=True)
                    continue
                out[filled : filled + take] = engine.render_block(pos, take) * gain
                filled += take
                pos += take
                if pos >= l1:
                    pos = l0
                    engine.seek(l0, keep_tails=True)
            return out, pos, False

        rem = max(0, n_tot - start_idx)
        take = min(frames, rem)
        if take <= 0:
            return np.zeros((frames, 2), dtype=np.float32), n_tot, True
        if take == frames:
            out = engine.render_block(start_idx, frames) * gain
        else:
            out = np.zeros((frames, 2), dtype=np.float32)
            out[:take] = engine.render_block(start_idx, take) * gain
        nxt = start_idx + take
        return out, nxt, (nxt >= n_tot)

    def _prefill_fifo(self, target_blocks: int = 6) -> None:
        block = 512
        for _ in range(target_blocks):
            with self._lock:
                eng = self.backing_engine
                if eng is None or self.paused or self.finished or len(self._out_fifo) >= target_blocks:
                    return
                p_idx = self._prod_idx
                loop_r = self.loop_range
                gain = self.backing_gain
                gen = self._stream_gen
                if loop_r is None and p_idx >= eng.total_samples:
                    return
            chunk, nxt, _ = self._render_engine_slice(eng, p_idx, block, loop_r, gain)
            with self._lock:
                if self._stream_gen == gen and self.backing_engine is eng:
                    self._out_fifo.append((chunk, p_idx))
                    self._prod_idx = nxt

    def _producer_loop(self) -> None:
        block = 512
        while self._running:
            with self._lock:
                eng = self.backing_engine
                need = (
                    eng is not None
                    and (not self.paused)
                    and (not self.finished)
                    and (self._preview_buf is None)
                    and (len(self._out_fifo) < 12)
                )
                p_idx = self._prod_idx
                loop_r = self.loop_range
                gain = self.backing_gain
                gen = self._stream_gen
                if eng is not None and loop_r is None and p_idx >= eng.total_samples:
                    need = False

            if not need or eng is None:
                time.sleep(0.004)
                continue

            chunk, nxt, _ = self._render_engine_slice(eng, p_idx, block, loop_r, gain)
            with self._lock:
                if self._stream_gen == gen and self.backing_engine is eng:
                    self._out_fifo.append((chunk, p_idx))
                    self._prod_idx = nxt

    def _pull_output_block(self, frames: int) -> Tuple[np.ndarray, int]:
        with self._lock:
            cur_idx = self.play_idx
            out = np.zeros((frames, 2), dtype=np.float32)
            if self._preview_buf is not None:
                self._preview_active = True
                rem_p = len(self._preview_buf) - self._preview_idx
                take_p = min(frames, rem_p)
                if take_p > 0:
                    out[:take_p] += self._preview_buf[self._preview_idx : self._preview_idx + take_p]
                    self._preview_idx += take_p
                if self._preview_idx >= len(self._preview_buf):
                    self._preview_buf = None
                    self._preview_idx = 0
                return out, cur_idx

            self._preview_active = False
            if self.paused or self.finished:
                return out, cur_idx

            # Streaming real-time backing path
            if self.backing_engine is not None:
                if self._out_fifo and len(self._out_fifo[0][0]) == frames:
                    chunk, c_idx = self._out_fifo.popleft()
                    n_tot = self.backing_engine.total_samples
                    if self.loop_range is not None:
                        l0, l1 = max(0, min(self.loop_range[0], n_tot - 1)), max(1, min(self.loop_range[1], n_tot))
                        nxt = c_idx + frames
                        if nxt >= l1:
                            nxt = l0 + ((nxt - l1) % max(1, l1 - l0))
                        self.play_idx = nxt
                    else:
                        self.play_idx = min(n_tot, c_idx + frames)
                        if self.play_idx >= n_tot:
                            self.finished = True
                    return chunk, c_idx

                # Direct fallback (offline snapshot / video render / rare underrun)
                chunk, nxt, eof = self._render_engine_slice(
                    self.backing_engine, cur_idx, frames, self.loop_range, self.backing_gain
                )
                self._stream_gen += 1
                self._out_fifo.clear()
                self.play_idx = nxt
                self._prod_idx = nxt
                if eof and self.loop_range is None:
                    self.finished = True
                return chunk, cur_idx

            # Pre-rendered backing_audio fallback path
            n_tot = len(self.backing_audio)
            if self.loop_range is not None:
                l0, l1 = self.loop_range
                l0 = max(0, min(l0, max(0, n_tot - 1)))
                l1 = max(l0 + 1, min(l1, n_tot))
                pos = cur_idx
                if pos < l0 or pos >= l1:
                    pos = l0
                filled = 0
                while filled < frames:
                    take = min(frames - filled, l1 - pos)
                    if take <= 0:
                        pos = l0
                        continue
                    out[filled : filled + take] = self.backing_audio[pos : pos + take] * self.backing_gain
                    filled += take
                    pos += take
                    if pos >= l1:
                        pos = l0
                self.play_idx = pos
                return out, cur_idx

            rem = n_tot - cur_idx
            take = min(frames, max(0, rem))
            if take > 0:
                out[:take] = self.backing_audio[cur_idx : cur_idx + take] * self.backing_gain
            self.play_idx = cur_idx + take
            if self.play_idx >= n_tot:
                self.finished = True
            return out, cur_idx

    def _push_mic_and_ref(self, mic_mono: np.ndarray, ref_mono: np.ndarray, block_start_idx: int) -> None:
        if len(ref_mono) != len(mic_mono):
            ref_mono = np.resize(ref_mono, len(mic_mono)).astype(np.float32, copy=False)

        with self._cal_lock:
            if self._cal_active:
                self._cal_mic_samples.append(mic_mono.copy())
                self._cal_ref_samples.append(ref_mono.copy())

        hop = self.pitch_tracker.hop_size
        center_lag = min(520, self.pitch_tracker.win_size // 2)

        with self._acc_lock:
            if len(self._mic_acc) == 0:
                self._acc_start_idx = int(block_start_idx)
            self._mic_acc = np.concatenate((self._mic_acc, mic_mono))
            self._ref_acc = np.concatenate((self._ref_acc, ref_mono))

            while len(self._mic_acc) >= hop:
                m_hop = self._mic_acc[:hop]
                r_hop = self._ref_acc[:hop]
                self._mic_acc = self._mic_acc[hop:]
                self._ref_acc = self._ref_acc[hop:]
                hop_end_idx = self._acc_start_idx + hop
                self._acc_start_idx += hop
                t_cur = max(0.0, (hop_end_idx - center_lag) / float(self.sr))

                pf = self.pitch_tracker.process_block(m_hop, r_hop, t_cur)
                if not self.paused and not self.finished and not self._preview_active:
                    ev = self.perf_tracker.update(pf)
                else:
                    ev = self.perf_tracker.evaluate_only(pf)
                with self._eval_lock:
                    self.last_eval = ev

    def _synthesize_demo_mic(self, ref_mono: np.ndarray, start_idx: int, frames: int) -> np.ndarray:
        delay = int(0.011 * self.sr)
        bleed = np.zeros(frames, dtype=np.float32)
        if delay < frames:
            bleed[delay:] = 0.15 * ref_mono[:-delay]
        t_vec = (start_idx + np.arange(frames, dtype=np.float64)) / float(self.sr)
        t_mid = float(t_vec[frames // 2])
        voice = np.zeros(frames, dtype=np.float64)

        vn = self.perf_tracker.active_note_at(t_mid)
        bar = self.perf_tracker.active_bar_at(t_mid)
        slot = self.perf_tracker.active_slot_at(t_mid)

        tgt_m: Optional[float] = None
        if self._cal_active and self._cal_mode == "voice":
            tgt_m = 60.0
        elif self._cal_active and self._cal_mode in ("noise", "bleed"):
            tgt_m = None
        elif vn is not None:
            tgt_m = self.perf_tracker._expected_target_midi(vn, t_mid)
        elif bar is not None and bar.solo_mode == "improv_zone" and slot is not None:
            cdef = self.song.chords[slot.chord_name]
            step = int((t_mid - bar.t0) / max(0.1, self.song.spb * 0.75))
            pc = cdef.triad_pcs[step % len(cdef.triad_pcs)]
            tgt_m = 60.0 + float(pc)

        if tgt_m is not None and (not self.paused or self._cal_mode == "voice") and not self.finished:
            drift_cents = (1.0 - self.demo_skill) * 38.0 * np.sin(2.0 * np.pi * 0.9 * t_vec)
            vib_c = 22.0 * np.sin(2.0 * np.pi * 5.4 * t_vec) if (vn is None or vn.dur_s > 0.45) else 0.0
            f0_vec = 440.0 * (2.0 ** ((tgt_m + (drift_cents + vib_c) / 100.0 - 69.0) / 12.0))
            ph = self._demo_phase + 2.0 * np.pi * np.cumsum(f0_vec) / float(self.sr)
            self._demo_phase = float(ph[-1] % (2.0 * np.pi))
            voice = 0.085 * (0.45 * np.sin(ph) + 0.40 * np.sin(2.0 * ph + 0.4) + 0.25 * np.sin(3.0 * ph + 0.9))

        noise = 0.0018 * self._rng.standard_normal(frames)
        return (bleed + voice + noise).astype(np.float32)

    def _sim_loop(self) -> None:
        block = 512
        next_t = time.perf_counter()
        while self._running:
            out, cur_idx = self._pull_output_block(block)
            ref_mono = 0.5 * (out[:, 0] + out[:, 1])
            mic_sim = self._synthesize_demo_mic(ref_mono, cur_idx, block)
            self._push_mic_and_ref(mic_sim, ref_mono, cur_idx)
            next_t += block / float(self.sr)
            slp = next_t - time.perf_counter()
            if slp > 0:
                time.sleep(slp)
            else:
                next_t = time.perf_counter()

    def start(self) -> str:
        if self._running:
            return self.backend_name
        self._running = True
        with self._lock:
            self._split_ref_buf = np.zeros(0, dtype=np.float32)
            self._split_ref_idx = self.play_idx

        if self.backing_engine is not None:
            self._prefill_fifo(6)
            self._prod_thread = threading.Thread(target=self._producer_loop, daemon=True)
            self._prod_thread.start()

        if self.demo_mode:
            self.backend_name = "Simulated Demo Singer"
            self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
            self._sim_thread.start()
            return self.backend_name

        try:
            import sounddevice as sd  # type: ignore

            def _duplex_cb(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                blk, idx0 = self._pull_output_block(frames)
                outdata[:] = blk
                ref_mono = 0.5 * (blk[:, 0] + blk[:, 1])
                mic_mono = indata[:, 0].astype(np.float32, copy=False)
                self._push_mic_and_ref(mic_mono, ref_mono, idx0)

            try:
                self._stream = sd.Stream(
                    samplerate=self.sr, blocksize=512, channels=(1, 2), dtype="float32",
                    latency="low", callback=_duplex_cb,
                )
                self._stream.start()
                self.backend_name = "sounddevice (Full-Duplex)"
                return self.backend_name
            except Exception:
                def _out_cb(outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    blk, idx0 = self._pull_output_block(frames)
                    outdata[:] = blk
                    r_m = 0.5 * (blk[:, 0] + blk[:, 1])
                    self._enqueue_split_ref(r_m, idx0)

                def _in_cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    mic_mono = indata[:, 0].astype(np.float32, copy=False)
                    r_buf, r_idx = self._dequeue_split_ref(len(mic_mono))
                    self._push_mic_and_ref(mic_mono, r_buf, r_idx)

                self._out_stream = sd.OutputStream(samplerate=self.sr, blocksize=512, channels=2, dtype="float32", callback=_out_cb)
                self._in_stream = sd.InputStream(samplerate=self.sr, blocksize=512, channels=1, dtype="float32", callback=_in_cb)
                self._out_stream.start()
                self._in_stream.start()
                self.backend_name = "sounddevice (Split I/O)"
                return self.backend_name
        except Exception:
            pass

        try:
            import pyaudio  # type: ignore

            pa = pyaudio.PyAudio()

            def _pa_out_cb(in_data: Any, frame_count: int, time_info: Any, status: Any) -> Tuple[bytes, int]:
                blk, idx0 = self._pull_output_block(frame_count)
                r_m = 0.5 * (blk[:, 0] + blk[:, 1])
                self._enqueue_split_ref(r_m, idx0)
                return blk.tobytes(), pyaudio.paContinue

            def _pa_in_cb(in_data: bytes, frame_count: int, time_info: Any, status: Any) -> Tuple[None, int]:
                mic = np.frombuffer(in_data, dtype=np.float32)
                r_buf, r_idx = self._dequeue_split_ref(len(mic))
                self._push_mic_and_ref(mic, r_buf, r_idx)
                return None, pyaudio.paContinue

            self._out_stream = pa.open(format=pyaudio.paFloat32, channels=2, rate=self.sr, output=True, frames_per_buffer=512, stream_callback=_pa_out_cb)
            self._in_stream = pa.open(format=pyaudio.paFloat32, channels=1, rate=self.sr, input=True, frames_per_buffer=512, stream_callback=_pa_in_cb)
            self._stream = pa
            self._out_stream.start_stream()
            self._in_stream.start_stream()
            self.backend_name = "PyAudio (Split I/O)"
            return self.backend_name
        except Exception:
            pass

        self.demo_mode = True
        self.backend_name = "Simulated Demo (No Audio Device)"
        self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self._sim_thread.start()
        return self.backend_name

    def stop(self) -> None:
        self._running = False
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=0.6)
            self._sim_thread = None
        if self._prod_thread is not None:
            self._prod_thread.join(timeout=0.6)
            self._prod_thread = None
        for strm in (self._stream, self._out_stream, self._in_stream):
            if strm is None:
                continue
            try:
                if hasattr(strm, "stop"):
                    strm.stop()
                if hasattr(strm, "stop_stream"):
                    strm.stop_stream()
                if hasattr(strm, "close"):
                    strm.close()
                if hasattr(strm, "terminate"):
                    strm.terminate()
            except Exception:
                pass
        self._stream = None
        self._out_stream = None
        self._in_stream = None

    def run_calibration_step(self, mode: str, duration_s: float = 1.2) -> Dict[str, Any]:
        with self._cal_lock:
            self._cal_mic_samples = []
            self._cal_ref_samples = []
            self._cal_mode = mode
            self._cal_active = True

        if mode == "bleed":
            n_cal = int(duration_s * self.sr)
            if self.backing_engine is not None:
                tmp_eng = RealtimeBackingEngine(
                    self.song,
                    self.backing_engine.profile,
                    speaker_safe=self.backing_engine.speaker_safe,
                    metronome=False,
                    sr=self.sr,
                )
                s0 = min(max(0, tmp_eng.total_samples - n_cal), int(self.song.ci_end_s * self.sr))
                tmp_eng.seek(s0)
                pulse = tmp_eng.render_block(s0, n_cal)
            else:
                start_samp = min(
                    max(0, len(self.backing_audio) - n_cal),
                    int(self.song.ci_end_s * self.sr),
                )
                end_samp = min(len(self.backing_audio), start_samp + n_cal)
                pulse = self.backing_audio[start_samp:end_samp]
                if len(pulse) < int(0.4 * self.sr):
                    pulse = np.zeros((n_cal, 2), dtype=np.float32)
            self.play_preview(pulse * self.backing_gain)

        time.sleep(duration_s)
        with self._cal_lock:
            self._cal_active = False
            self._cal_mode = ""
            mic_list = list(self._cal_mic_samples)
            ref_list = list(self._cal_ref_samples)

        if not mic_list:
            return {"ok": False, "reason": "No mic samples received"}

        mic_arr = np.concatenate(mic_list).astype(np.float64)
        ref_arr = np.concatenate(ref_list).astype(np.float64)

        trim = int(0.15 * self.sr)
        if len(mic_arr) > trim + int(0.35 * self.sr):
            mic_eval = mic_arr[trim:]
            ref_eval = ref_arr[trim:] if len(ref_arr) == len(mic_arr) else ref_arr
        else:
            mic_eval = mic_arr
            ref_eval = ref_arr

        sos = self.pitch_tracker._bp_sos
        mic_bp = signal.sosfilt(sos, mic_eval)
        ref_bp = signal.sosfilt(sos, ref_eval)
        mic_rms = float(np.sqrt(np.mean(mic_bp * mic_bp)))
        ref_rms = float(np.sqrt(np.mean(ref_bp * ref_bp)))

        if mode == "noise":
            with self.pitch_tracker._lock:
                self.pitch_tracker.noise_floor_rms = float(np.clip(mic_rms, 0.0012, 0.04))
                nf = self.pitch_tracker.noise_floor_rms
            return {"ok": True, "noise_floor_rms": nf}

        if mode == "bleed":
            if ref_rms > 1e-4:
                raw_ratio = mic_rms / ref_rms
                win = self.pitch_tracker.win_size
                post_energies: List[float] = []
                ref_hist = np.zeros(8192, dtype=np.float64)
                for i in range(0, len(mic_bp) - win, 512):
                    m_w = mic_bp[i : i + win]
                    r_end = min(len(ref_bp), i + win)
                    r_start = max(0, r_end - 8192)
                    seg = ref_bp[r_start:r_end]
                    if len(seg) < 8192:
                        ref_hist[:-len(seg)] = 0.0
                        ref_hist[-len(seg):] = seg
                    else:
                        ref_hist[:] = seg
                    cleaned, _, _ = YinPitchTracker._echo_suppress_core(m_w, ref_hist)
                    post_energies.append(float(np.mean(cleaned * cleaned)))
                post_rms = math.sqrt(float(np.mean(post_energies))) if post_energies else mic_rms
                post_ratio = post_rms / ref_rms
                measured_ratio = max(post_ratio * 2.2, raw_ratio * 0.70)
            else:
                measured_ratio = 0.85

            with self.pitch_tracker._lock:
                self.pitch_tracker.bleed_ratio = float(np.clip(measured_ratio, 0.28, 4.5))
                br = self.pitch_tracker.bleed_ratio
            return {
                "ok": True,
                "bleed_ratio": br,
                "mic_bp_rms": mic_rms,
                "ref_bp_rms": ref_rms,
            }

        if mode == "voice":
            hop = 512
            win = 2048
            midis: List[float] = []
            tmp_tr = YinPitchTracker(self.sr, win, hop, 72.0, 1200.0)
            tmp_tr.set_speaker_safe(False)
            tmp_tr.noise_floor_rms = self.pitch_tracker.noise_floor_rms
            for i in range(0, len(mic_eval) - hop, hop):
                pf = tmp_tr.process_block(mic_eval[i : i + hop], None, i / float(self.sr))
                if pf.voiced and pf.conf > 0.75:
                    midis.append(pf.midi)
            if len(midis) < 4:
                return {"ok": False, "reason": "Keep singing steadily for 1.5s"}
            med = float(np.median(midis))
            rec = recommend_range_for_midi(med)
            return {
                "ok": True,
                "center_midi": med,
                "center_note": midi_to_name(med),
                "recommended_range": rec,
            }

        return {"ok": False, "reason": f"Unknown calibration mode: {mode}"}


# ==============================================================================
# 7. SELF-TEST
# ==============================================================================

def _build_selftest_song_dict() -> Dict[str, Any]:
    return {
        "schema": "vocal_trainer_v1",
        "meta": {
            "title": "Self-Test Etude",
            "artist": "Studio Test",
            "genre": "Warmup",
            "difficulty": 1,
            "bpm": 100.0,
            "time_sig": [4, 4],
            "key": "C Major",
            "prefer_flats": False,
            "count_in_beats": 4,
            "tail_s": 1.0,
            "description": "Built-in verification chart.",
        },
        "chords": {
            "C": {"root_pc": 0, "triad_pcs": [0, 4, 7], "color_pcs": [11], "bass_root": "C2", "voicing": []},
            "G": {"root_pc": 7, "triad_pcs": [7, 11, 2], "color_pcs": [5], "bass_root": "G2", "voicing": []},
        },
        "scales": {
            "C_maj": {"name": "C Major", "pcs": [0, 2, 4, 5, 7, 9, 11], "prefer_flats": False},
        },
        "audio_config": {},
        "drum_grooves": {
            "pulse": {
                "crash_on_start": False,
                "hits": [
                    {"beat": 0.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
                    {"beat": 1.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
                    {"beat": 2.0, "piece": "kick", "vel": 0.8, "pan": 0.0},
                    {"beat": 3.0, "piece": "sidestick", "vel": 0.7, "pan": 0.1},
                ],
            }
        },
        "bass_patterns": {
            "root_fifth": [
                {"beat": 0.0, "dur": 1.6, "interval": 0, "vel": 0.85},
                {"beat": 2.0, "dur": 1.5, "interval": 7, "vel": 0.75},
            ]
        },
        "sections": [
            {
                "id": 1,
                "name": "Warmup",
                "subtitle": "C Major Triad",
                "kind": "warmup",
                "color_hex": "#38C2F8",
                "scale": "C_maj",
                "drum_groove": "pulse",
                "bass_pattern": "root_fifth",
                "dyn": 0.85,
                "tip": "Relax your jaw and support from the diaphragm.",
                "bars": [
                    {
                        "chords": [{"beat": 0.0, "dur": 4.0, "chord": "C"}],
                        "lyric_line": "Do Re Mi Sol",
                        "lyric_next": "La Sol Fa Mi",
                        "notes": [
                            {"beat": 0.0, "dur": 1.0, "note": "C4", "syllable": "Do"},
                            {"beat": 1.0, "dur": 1.0, "note": "D4", "syllable": "Re"},
                            {"beat": 2.0, "dur": 1.0, "note": "E4", "syllable": "Mi"},
                            {"beat": 3.0, "dur": 1.0, "note": "G4", "syllable": "Sol", "art": "vibrato"},
                        ],
                    },
                    {
                        "chords": [{"beat": 0.0, "dur": 4.0, "chord": "G"}],
                        "lyric_line": "Freestyle Solo",
                        "lyric_next": "",
                        "solo_mode": "improv_zone",
                        "notes": [],
                    },
                ],
            }
        ],
    }


def run_self_test() -> bool:
    t0 = time.time()
    print("=== VOCAL_TRAINER_LIB SELF-TEST ===")

    sample_path = os.path.join("songs", "01_vocal_warmup_and_solo.json")
    tmp_path: Optional[str] = None
    if not os.path.exists(sample_path):
        fd, tmp_path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_build_selftest_song_dict(), fh)
        sample_path = tmp_path

    try:
        song = VocalSongCompiler.compile(sample_path)
        shift = compute_auto_transpose(song, VOCAL_RANGES["baritone"])
        song_t = VocalSongCompiler.compile(sample_path, transpose_st=shift)
        assert len(song.notes) >= 4 and len(song_t.notes) == len(song.notes)
        print(f"  [1/5] Song Compilation & Auto-Transpose: PASSED ({song.title}, {len(song.notes)} notes, shift={shift:+d}st)")

        rt_eng = RealtimeBackingEngine(song, VOCAL_RANGES["auto"], speaker_safe=True)
        rt_blocks = [rt_eng.render_block(i * 512, 512) for i in range(40)]
        rt_audio = np.concatenate(rt_blocks, axis=0)
        rt_spec = rt_eng.get_live_spectrum()
        assert rt_audio.shape == (40 * 512, 2) and rt_spec.shape == (16,)
        assert not np.any(np.isnan(rt_audio)) and float(np.max(np.abs(rt_audio))) <= 1.0
        print(f"  [2/5] Real-Time On-the-Fly Synthesis: PASSED (shape={rt_audio.shape}, live_spec={rt_spec.shape})")

        renderer = SpeakerSafeBackingRenderer(song, VOCAL_RANGES["auto"], speaker_safe=True)
        audio, spec = renderer.render_backing()
        assert audio.ndim == 2 and audio.shape[1] == 2
        assert spec.ndim == 2 and spec.shape[1] == 16
        assert float(np.max(np.abs(audio))) <= 1.0
        print(f"  [3/5] Batch Backing Synthesis: PASSED (shape={audio.shape}, spec={spec.shape})")

        tr = YinPitchTracker(SR, 2048, 512, 75.0, 1120.0)
        tt = np.arange(8192, dtype=np.float64) / SR
        a4_sig = 0.09 * (0.6 * np.sin(2.0 * np.pi * 440.0 * tt) + 0.3 * np.sin(4.0 * np.pi * 440.0 * tt))
        pf_last = None
        for i in range(0, len(a4_sig), 512):
            pf_last = tr.process_block(a4_sig[i : i + 512], np.zeros(512), i / SR)
        assert pf_last is not None and pf_last.voiced
        cents_a4 = abs((pf_last.midi - 69.0) * 100.0)
        assert cents_a4 < 4.0, f"A4 error too large: {cents_a4:.2f}c"

        tr.reset_buffers()
        bleed_start = min(len(audio) - 8192, int(song.ci_end_s * SR) + 2048)
        ref_slice = 0.5 * (audio[bleed_start : bleed_start + 8192, 0] + audio[bleed_start : bleed_start + 8192, 1]) * 0.55
        false_voiced = 0
        for i in range(0, len(ref_slice), 512):
            r_blk = ref_slice[i : i + 512]
            m_blk = 0.25 * r_blk
            pf_b = tr.process_block(m_blk, r_blk, i / SR)
            if pf_b.voiced:
                false_voiced += 1
        assert false_voiced == 0, f"Speaker bleed false triggers: {false_voiced}"
        print(f"  [4/5] YinPitchTracker & Bleed Rejection: PASSED (A4 err={cents_a4:.2f}c, false_bleed=0)")

        tr.reset_buffers()
        rt_eng.seek(0)
        perf = VocalPerformanceTracker(song, octave_free=True)
        sess = AudioSession(song, None, tr, perf, backing_engine=rt_eng, backing_gain=0.55, demo_mode=True, demo_skill=0.92)
        n_blocks = int(min(rt_eng.total_samples - 512, int((song.ci_end_s + 6.0) * SR)) // 512)
        for _ in range(n_blocks):
            out_blk, idx0 = sess._pull_output_block(512)
            ref_m = 0.5 * (out_blk[:, 0] + out_blk[:, 1])
            mic_s = sess._synthesize_demo_mic(ref_m, idx0, 512)
            sess._push_mic_and_ref(mic_s, ref_m, idx0)
        snap = perf.snapshot()
        summ = snap["summary"]
        assert len(snap["trail"]) > 0
        assert summ["accuracy_pct"] > 75.0 and summ["score"] > 500, f"Unexpected summary: {summ}"
        print(f"  [5/5] Streaming Demo Singing & Scoring: PASSED (Score={summ['score']}, Acc={summ['accuracy_pct']:.1f}%, Grade={summ['grade']})")

        print(f"=== ALL TESTS PASSED in {time.time() - t0:.2f}s ===")
        return True
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    run_self_test()
