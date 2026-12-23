#!/usr/bin/env python3
"""
westbound_train_music_video.py
==============================
Self-contained end-to-end Westbound Train ("Number Nine") Music Video Generator:
  1. Separates vocals with Demucs & runs 20ms CTC forced alignment (MMS-300M)
     on song.mp3 + hardcoded lyrics (cached in ./models_cache, ./stems_cache,
     and song_aligned.json).
  2. Renders an atmospheric 1280x720 midnight steam-locomotive westward journey
     ("Number Nine" 4-6-2 Express with kinematic spoked drive wheels, piston &
     coupling rods, golden headlight cone, firebox ember glow, whistle steam blasts,
     rising sparks, illuminated observation coach, and an animated singing cowboy
     troubadour with boots & acoustic guitar) gliding across 6 lyric-synced parallax
     biomes (Rail Yard -> Red Clay Canyons -> Kansas Cornfields -> Rocky Mountains
     & Silver Mist -> Mojave Highway Ghosts -> Coastal Ridge & Golden Shore).
  3. Composites bold Western/Railroad 3D/silver-steel/brass-gold/ember-fire
     kinetic karaoke lyrics (Rye, Alfa Slab One, Arvo) & PostFX synced to the
     exact aligned word timestamps and bass beat, muxed straight with song.mp3.
"""

from __future__ import annotations

import os
import sys
import gc
import re
import json
import time
import math
import inspect
import argparse
import difflib
import subprocess
import urllib.parse
import urllib.request
import concurrent.futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ==============================================================================
# 0. ENV GUARDS & MODEL CACHE REDIRECTION BEFORE IMPORTING TORCH / CV2
# ==============================================================================
BASE_DIR = os.path.abspath(".")
MODELS_CACHE_DIR = os.path.join(BASE_DIR, "models_cache")
STEMS_CACHE_DIR = os.path.join(BASE_DIR, "stems_cache")
FONTS_CACHE_DIR = os.path.join(BASE_DIR, "fonts")
os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
os.makedirs(STEMS_CACHE_DIR, exist_ok=True)
os.makedirs(FONTS_CACHE_DIR, exist_ok=True)

os.environ["TORCH_HOME"] = os.path.join(MODELS_CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(MODELS_CACHE_DIR, "huggingface")
os.environ["HF_HUB_CACHE"] = os.path.join(MODELS_CACHE_DIR, "huggingface", "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
os.environ["XDG_CACHE_HOME"] = MODELS_CACHE_DIR

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from PIL import Image, ImageDraw, ImageFont
import cv2
import torch

try:
    from demucs.pretrained import get_model as demucs_get_model
    from demucs.apply import apply_model as demucs_apply_model
except ImportError:
    print("[!] Missing 'demucs'. Install with:")
    print("    pip install demucs opencv-python pillow scipy numpy git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git")
    sys.exit(1)

try:
    from ctc_forced_aligner import (
        load_audio as ctc_load_audio,
        load_alignment_model,
        generate_emissions,
        preprocess_text,
        get_alignments,
        get_spans,
        postprocess_results,
    )
except ImportError:
    print("[!] Missing 'ctc-forced-aligner'. Install with:")
    print("    pip install git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git")
    sys.exit(1)


# ==============================================================================
# HARDCODED WESTBOUND TRAIN LYRICS & VIDEO CONSTANTS
# ==============================================================================
DEFAULT_WESTBOUND_LYRICS = """Pack up your boots and your old guitar,
We're catching number nine from the rail yard.
Steel wheels humming on the midnight track,
Once we roll west we ain't coming back!
Past the red clay and the cottonwood trees,
Chasing down the canyon and the desert breeze.
Boiler's running hot and the whistle blows,
Everybody knows where the iron horse goes!
Rolling westbound, riding on the silver line!
Moonlight shining, leaving all the blues behind!
Hear that thunder, burning through the midnight sky!
Westbound train is gonna fly!
Kansas cornfields fading in the dark,
Engine throwing sparks like a shooting star.
Climbing up the Rockies through the silver mist,
Every mile marker feels like a gift!
Mojave moonlight on the window glass,
Watching all the ghosts of the highway pass.
One more ridge before the ocean roar,
Wait till we roll down to that golden shore!
Rolling westbound, riding on the silver line!
Moonlight shining, leaving all the blues behind!
Hear that thunder, burning through the midnight sky!
Westbound train is gonna fly!
Rolling westbound, riding on the silver line!
Moonlight shining, leaving all the blues behind!
Hear that thunder, burning through the midnight sky!
Westbound train is gonna fly!"""

WIDTH = 1280
HEIGHT = 720
FPS = 30.0
TILE_W = 1280
STRIP_Y0 = 210
STRIP_Y1 = 628
STRIP_H = STRIP_Y1 - STRIP_Y0
RAIL_Y = 626


# ==============================================================================
# 1. AUDIO DECODING & CACHED DEMUCS + CTC NEURAL FORCED ALIGNMENT
# ==============================================================================
def decode_audio_ffmpeg(audio_path: str, sr: int = 44100, channels: int = 2) -> np.ndarray:
    if not os.path.exists(audio_path):
        raise FileNotFoundError(
            f"Audio file not found: '{audio_path}'. Place song.mp3 in the current folder or pass --audio."
        )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(audio_path),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", str(channels), "-ar", str(sr),
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw, err = proc.communicate()
    if proc.returncode != 0 or not raw:
        raise RuntimeError(f"FFmpeg decode failed: {err.decode('utf-8', errors='replace')}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).T
    else:
        arr = arr[None, :]
    return np.ascontiguousarray(arr)


def _clear_torch_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def separate_vocals_demucs(audio_path: str, model_name: str = "htdemucs", shifts: int = 1, force: bool = False) -> str:
    stem_base = re.sub(r"[^a-zA-Z0-9._-]+", "_", os.path.splitext(os.path.basename(audio_path))[0])
    vocals_wav = os.path.join(STEMS_CACHE_DIR, f"{stem_base}_{model_name}_vocals.wav")

    if not force and os.path.exists(vocals_wav) and os.path.getsize(vocals_wav) > 10000:
        print(f"[+] Using cached Demucs vocal stem: {vocals_wav}")
        return vocals_wav

    print(f"[*] Loading Demucs '{model_name}' (cache: {os.environ['TORCH_HOME']})...")
    model = demucs_get_model(model_name)
    model.eval()
    sr = int(model.samplerate)
    ch = int(model.audio_channels)

    wav_np = decode_audio_ffmpeg(audio_path, sr=sr, channels=ch)
    wav_t = torch.from_numpy(wav_np).contiguous()

    ref = wav_t.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    wav_norm = (wav_t - ref_mean) / ref_std

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"[*] Separating vocals with Demucs on '{device}' (shifts={shifts})...")
    t0 = time.time()
    try:
        with torch.no_grad():
            sources = demucs_apply_model(
                model, wav_norm.unsqueeze(0), device=device,
                shifts=max(1, int(shifts)), split=True, overlap=0.25, progress=True
            )[0]
    except Exception as exc:
        if device != "cpu":
            print(f"[!] Demucs '{device}' fallback to 'cpu' ({exc})")
            with torch.no_grad():
                sources = demucs_apply_model(
                    model, wav_norm.unsqueeze(0), device="cpu",
                    shifts=max(1, int(shifts)), split=True, overlap=0.25, progress=True
                )[0]
        else:
            raise

    voc_idx = model.sources.index("vocals")
    vocals = (sources[voc_idx].cpu() * ref_std + ref_mean).numpy()
    vocals_i16 = np.clip(vocals.T * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(vocals_wav, sr, vocals_i16)
    print(f"[+] Saved vocal stem in {time.time() - t0:.2f}s -> {vocals_wav}")

    del model, sources, wav_t, wav_norm
    _clear_torch_cache()
    return vocals_wav


def _compute_vocal_envelope(vocals_wav: str):
    sr, data = wavfile.read(vocals_wav)
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    else:
        x = data.astype(np.float32)
    if x.ndim == 2:
        x = np.mean(x, axis=1)

    total_sec = len(x) / float(sr)
    hop = max(1, int(round(0.01 * sr)))
    n_fr = len(x) // hop
    if n_fr < 10:
        return np.zeros(1, dtype=np.float32), total_sec, -60.0, -40.0, -35.0

    frames = x[:n_fr * hop].reshape(n_fr, hop)
    rms_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_sm = uniform_filter1d(rms_db, size=5)

    valid = rms_sm[rms_sm > -85.0]
    if len(valid) < 10:
        return rms_sm, total_sec, -60.0, -40.0, -35.0

    p05 = float(np.percentile(valid, 5))
    p95 = float(np.percentile(valid, 95))
    sil_thr = min(max(p05 + 4.0, p95 - 32.0), p95 - 26.0)
    hold_thr = p95 - 19.0
    active_thr = p95 - 18.0
    return rms_sm, total_sec, sil_thr, hold_thr, active_thr


def _calibrate_emissions_with_vocals(
    emissions, stride_ms, rms_sm, sil_thr, active_thr, vocab_size,
    blank_id=0, blank_bias=0.35, silence_boost=4.0, star_penalty=0.0,
):
    em = emissions.detach().to("cpu", dtype=torch.float32)
    orig_ndim = em.ndim
    if orig_ndim == 3:
        em_2d = em[0]
    elif orig_ndim == 2:
        em_2d = em
    else:
        return em

    n_ctc, n_cols = em_2d.shape
    n_env = len(rms_sm)
    if n_ctc == 0 or n_env < 2:
        return em

    has_star_col = (n_cols == int(vocab_size) + 1)
    vocab_lp = em_2d[:, :-1].clone() if has_star_col else em_2d.clone()
    star_lp = em_2d[:, -1].clone() if has_star_col else None

    t_ctc = (np.arange(n_ctc, dtype=np.float64) + 0.5) * (float(stride_ms) / 1000.0)
    idx_env = np.clip(np.round(t_ctc * 100.0).astype(np.int64), 0, n_env - 1)
    env_ctc = rms_sm[idx_env]

    is_sil_np = env_ctc < sil_thr
    act_ramp_np = np.clip((env_ctc - sil_thr) / max(1e-3, active_thr - sil_thr), 0.0, 1.0)

    bias_vec = np.zeros(n_ctc, dtype=np.float32)
    if silence_boost > 0.0:
        bias_vec[is_sil_np] = float(silence_boost)
    if blank_bias > 0.0:
        bias_vec[~is_sil_np] = -float(blank_bias) * act_ramp_np[~is_sil_np].astype(np.float32)

    if np.any(bias_vec != 0.0):
        vocab_lp[:, int(blank_id)] += torch.from_numpy(bias_vec)
        vocab_lp = torch.log_softmax(vocab_lp, dim=-1)

    if has_star_col:
        if star_penalty > 0.0:
            is_sil_t = torch.from_numpy(is_sil_np)
            star_lp[is_sil_t] = 0.0
            star_lp[~is_sil_t] = -float(abs(star_penalty))
        out_2d = torch.cat([vocab_lp, star_lp.unsqueeze(1)], dim=1)
    else:
        out_2d = vocab_lp

    return out_2d.unsqueeze(0) if orig_ndim == 3 else out_2d


def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", s.lower())


def _est_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]+", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    cnt = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ye", "ee")) and cnt > 1:
        cnt -= 1
    return max(1, cnt)


def _map_ctc_words_to_lines(raw_lines, ctc_words):
    flat_orig = []
    for li, line in enumerate(raw_lines):
        for tok in line.split():
            if not re.search(r"[a-zA-Z0-9]", tok):
                continue
            flat_orig.append((li, tok, _norm_tok(tok)))

    ctc_clean = [w for w in ctc_words if w.get("text") and w.get("text") != "<star>"]
    if not ctc_clean:
        raise RuntimeError("CTC forced aligner returned zero aligned words.")

    if len(ctc_clean) == len(flat_orig):
        mapped = [
            (li, raw_tok, float(cw["start"]), float(cw["end"]), float(cw.get("score", 0.0)))
            for (li, raw_tok, _), cw in zip(flat_orig, ctc_clean)
        ]
    else:
        orig_norms = [x[2] or x[1].lower() for x in flat_orig]
        ctc_norms = [_norm_tok(w["text"]) or w["text"].lower() for w in ctc_clean]
        sm = difflib.SequenceMatcher(None, orig_norms, ctc_norms, autojunk=False)
        assigned = [None] * len(flat_orig)

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    cw = ctc_clean[j1 + k]
                    assigned[i1 + k] = (float(cw["start"]), float(cw["end"]), float(cw.get("score", 0.0)))
            elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
                s_span = float(ctc_clean[j1]["start"])
                e_span = float(ctc_clean[j2 - 1]["end"])
                scores_j = [float(ctc_clean[j].get("score", 0.0)) for j in range(j1, j2)]
                avg_sc = float(np.mean(scores_j)) if scores_j else 0.0
                n_o = i2 - i1
                for k in range(n_o):
                    ws = s_span + (e_span - s_span) * (k / n_o)
                    we = s_span + (e_span - s_span) * ((k + 1) / n_o)
                    assigned[i1 + k] = (ws, we, avg_sc)

        for idx in range(len(assigned)):
            if assigned[idx] is None:
                prev_e = assigned[idx - 1][1] if idx > 0 and assigned[idx - 1] is not None else 0.0
                next_s = None
                for k in range(idx + 1, len(assigned)):
                    if assigned[k] is not None:
                        next_s = assigned[k][0]
                        break
                if next_s is None:
                    next_s = prev_e + 0.25
                assigned[idx] = (prev_e, max(prev_e + 0.06, next_s), 0.0)

        mapped = [
            (li, raw_tok, assigned[idx][0], assigned[idx][1], assigned[idx][2])
            for idx, (li, raw_tok, _) in enumerate(flat_orig)
        ]

    lines_words = [[] for _ in raw_lines]
    for li, tok, ws, we, sc in mapped:
        lines_words[li].append({
            "word": tok,
            "start": ws,
            "end": max(ws + 0.03, we),
            "score": sc,
        })
    return [lw for lw in lines_words if lw]


def _rebalance_held_then_fastforward_line(words, rms_sm, sil_thr):
    n = len(words)
    if n < 3:
        return
    n_fr = len(rms_sm)
    durs = [w["end"] - w["start"] for w in words]

    for i in range(n - 2):
        span_to_next = words[i + 1]["start"] - words[i]["start"]
        if max(durs[i], span_to_next) < 1.45:
            continue
        tail = words[i + 1:]
        tail_span = tail[-1]["end"] - tail[0]["start"]
        if tail_span / len(tail) >= 0.12:
            continue

        f0 = max(0, min(n_fr - 1, int(round(words[i]["start"] * 100))))
        f1 = max(f0 + 1, min(n_fr, int(round(words[-1]["end"] * 100))))
        active = np.where(rms_sm[f0:f1] >= sil_thr)[0]
        if len(active) < 15:
            continue

        act_start = (f0 + int(active[0])) * 0.01
        act_end = (f0 + int(active[-1]) + 1) * 0.01
        sub = words[i:]
        syls = [_est_syllables(w["word"]) for w in sub]
        total_syl = sum(syls)
        span = act_end - act_start

        max_reasonable = max(1.8, 0.45 * total_syl)
        if span > max_reasonable:
            act_start = max(act_start, act_end - max_reasonable)
            span = act_end - act_start

        gap = 0.02
        usable = max(0.08 * len(sub), span - gap * (len(sub) - 1))
        cur = act_start
        for k, w in enumerate(sub):
            wd = usable * (syls[k] / total_syl)
            w["start"] = cur
            w["end"] = cur + wd
            cur += wd + gap
        break


def _refine_with_vocal_envelope(lines_words, rms_sm, total_sec, sil_thr, hold_thr):
    n_fr = len(rms_sm)
    if n_fr < 10:
        return total_sec
    flat_words = [w for lw in lines_words for w in lw]
    if not flat_words:
        return total_sec

    line_final_ids = {id(lw[-1]) for lw in lines_words if lw}
    min_durs = [min(0.22, max(0.08, 0.06 * _est_syllables(w["word"]))) for w in flat_words]

    for w in flat_words:
        f0 = max(0, min(n_fr - 1, int(round(w["start"] * 100))))
        f1 = max(f0 + 1, min(n_fr, int(round(w["end"] * 100))))
        if rms_sm[f0] < sil_thr:
            active = np.where(rms_sm[f0:f1] >= sil_thr)[0]
            if len(active) > 0:
                new_s = (f0 + int(active[0])) * 0.01
                if new_s < w["end"] - 0.04:
                    w["start"] = new_s

    for idx, w in enumerate(flat_words):
        if id(w) not in line_final_ids:
            continue
        next_s = flat_words[idx + 1]["start"] if idx + 1 < len(flat_words) else total_sec
        if next_s - w["end"] > 0.12:
            max_end_fr = min(n_fr, int(round(min(next_s - 0.02, w["end"] + 1.8) * 100)))
            f_cur = max(0, min(n_fr - 1, int(round(w["end"] * 100))))
            if f_cur < max_end_fr:
                last_loud = f_cur
                quiet_run = 0
                for fr in range(f_cur, max_end_fr):
                    if rms_sm[fr] >= hold_thr:
                        last_loud = fr
                        quiet_run = 0
                    else:
                        quiet_run += 1
                        if quiet_run >= 8:
                            break
                if last_loud > f_cur:
                    w["end"] = min(next_s - 0.02, (last_loud + 2) * 0.01)

    for idx, w in enumerate(flat_words):
        dur = w["end"] - w["start"]
        md = min_durs[idx]
        if dur < md:
            prev_e = flat_words[idx - 1]["end"] + 0.015 if idx > 0 else 0.0
            next_s = flat_words[idx + 1]["start"] - 0.015 if idx + 1 < len(flat_words) else total_sec
            need = md - dur

            avail_fwd = max(0.0, next_s - w["end"])
            if avail_fwd > 0.01:
                max_f = min(n_fr - 1, int(round((w["end"] + min(need, avail_fwd)) * 100)))
                f_cur = max(0, min(n_fr - 1, int(round(w["end"] * 100))))
                fwd_add = 0.0
                for fr in range(f_cur, max_f + 1):
                    if rms_sm[fr] >= sil_thr:
                        fwd_add = (fr - f_cur + 1) * 0.01
                    else:
                        break
                take_fwd = min(need, avail_fwd, fwd_add)
                w["end"] += take_fwd
                need -= take_fwd

            avail_bwd = max(0.0, w["start"] - prev_e)
            if need > 0.005 and avail_bwd > 0.01:
                min_f = max(0, int(round((w["start"] - min(need, avail_bwd)) * 100)))
                f_cur = max(0, min(n_fr - 1, int(round(w["start"] * 100))))
                bwd_add = 0.0
                for fr in range(f_cur, min_f - 1, -1):
                    if rms_sm[fr] >= sil_thr:
                        bwd_add = (f_cur - fr + 1) * 0.01
                    else:
                        break
                take_bwd = min(need, avail_bwd, bwd_add)
                w["start"] -= take_bwd

    for lw in lines_words:
        _rebalance_held_then_fastforward_line(lw, rms_sm, sil_thr)

    prev_end = 0.0
    for w in flat_words:
        w["start"] = round(max(prev_end, w["start"]), 3)
        w["end"] = round(max(w["start"] + 0.02, w["end"]), 3)
        w["score"] = round(w.get("score", 0.0), 4)
        prev_end = w["end"]

    return total_sec


def align_song_neural(
    audio_path: str,
    lyrics_text: str,
    language: str = "eng",
    demucs_model: str = "htdemucs",
    demucs_shifts: int = 1,
    batch_size: int = 4,
    window_size: int = 30,
    context_size: int = 4,
    blank_bias: float = 0.35,
    silence_boost: float = 4.0,
    star_penalty: float = 0.0,
    star_frequency: str = "segment",
    merge_threshold: float = 0.0,
    force_stem: bool = False,
) -> Dict[str, Any]:
    t_total0 = time.time()
    raw_lines = [l.strip() for l in lyrics_text.strip().splitlines() if l.strip()]
    if not raw_lines:
        raise ValueError("Lyrics text is empty.")

    vocals_wav = separate_vocals_demucs(
        audio_path, model_name=demucs_model, shifts=demucs_shifts, force=force_stem
    )
    rms_sm, total_dur, sil_thr, hold_thr, active_thr = _compute_vocal_envelope(vocals_wav)

    align_device = "cuda" if torch.cuda.is_available() else "cpu"
    align_dtype = torch.float16 if align_device == "cuda" else torch.float32
    print(f"[*] Loading CTC alignment model on '{align_device}' (cache: {os.environ['HF_HOME']})...")
    t_align0 = time.time()
    alignment_model, alignment_tokenizer = load_alignment_model(align_device, dtype=align_dtype)
    audio_waveform = ctc_load_audio(vocals_wav, alignment_model.dtype, alignment_model.device)

    clean_words = []
    for line in raw_lines:
        for tok in line.split():
            if not re.search(r"[a-zA-Z0-9]", tok):
                continue
            cw = re.sub(r"[^\w']+", "", tok).strip()
            clean_words.append(cw if cw else tok)
    full_text = " ".join(clean_words)

    em_sig = inspect.signature(generate_emissions).parameters
    em_kwargs = {"batch_size": int(batch_size)}
    if "window_length" in em_sig:
        em_kwargs["window_length"] = int(window_size)
    if "context_length" in em_sig:
        em_kwargs["context_length"] = int(context_size)

    print(f"[*] Running MMS-300M emissions & CTC forced alignment (context={context_size}s)...")
    emissions, stride = generate_emissions(alignment_model, audio_waveform, **em_kwargs)

    del alignment_model, audio_waveform
    _clear_torch_cache()

    vocab_dict = alignment_tokenizer.get_vocab()
    blank_id = vocab_dict.get("<blank>", 0)
    emissions = _calibrate_emissions_with_vocals(
        emissions=emissions, stride_ms=stride, rms_sm=rms_sm,
        sil_thr=sil_thr, active_thr=active_thr, vocab_size=len(vocab_dict),
        blank_id=blank_id, blank_bias=blank_bias,
        silence_boost=silence_boost, star_penalty=star_penalty,
    )

    prep_sig = inspect.signature(preprocess_text).parameters
    prep_kwargs = {"language": language}
    if "split_size" in prep_sig:
        prep_kwargs["split_size"] = "word"
    if "star_frequency" in prep_sig:
        prep_kwargs["star_frequency"] = star_frequency

    try:
        tokens_starred, text_starred = preprocess_text(full_text, romanize=True, **prep_kwargs)
    except Exception:
        tokens_starred, text_starred = preprocess_text(full_text, romanize=False, **prep_kwargs)

    segments, scores, blank_token = get_alignments(emissions, tokens_starred, alignment_tokenizer)
    spans = get_spans(tokens_starred, segments, blank_token)

    post_sig = inspect.signature(postprocess_results).parameters
    post_kwargs = {}
    if "merge_threshold" in post_sig:
        post_kwargs["merge_threshold"] = float(merge_threshold)
    word_timestamps = postprocess_results(text_starred, spans, stride, scores, **post_kwargs)
    print(f"[+] CTC alignment finished in {time.time() - t_align0:.2f}s ({len(word_timestamps)} segments)")

    del emissions, alignment_tokenizer
    _clear_torch_cache()

    lines_words = _map_ctc_words_to_lines(raw_lines, word_timestamps)
    _refine_with_vocal_envelope(lines_words, rms_sm, total_dur, sil_thr, hold_thr)

    non_empty_raw = [l for l in raw_lines if any(re.search(r"[a-zA-Z0-9]", t) for t in l.split())]
    aligned_lines = []
    for li, (text, lw) in enumerate(zip(non_empty_raw, lines_words)):
        aligned_lines.append({
            "line_idx": li,
            "text": text,
            "start": lw[0]["start"],
            "end": lw[-1]["end"],
            "words": lw,
        })

    return {
        "metadata": {
            "audio_path": audio_path,
            "vocals_wav": vocals_wav,
            "demucs_model": demucs_model,
            "total_duration": round(total_dur, 3),
            "singing_start": aligned_lines[0]["start"],
            "singing_end": aligned_lines[-1]["end"],
            "num_lines": len(aligned_lines),
            "runtime_sec": round(time.time() - t_total0, 3),
        },
        "lines": aligned_lines,
    }


def export_lrc(result: Dict[str, Any]) -> str:
    def fmt(sec: float) -> str:
        return f"{int(sec // 60):02d}:{sec % 60:05.2f}"
    out = []
    for l in result["lines"]:
        parts = [f"<{fmt(w['start'])}> {w['word']}" for w in l["words"]]
        out.append(f"[{fmt(l['start'])}] " + " ".join(parts))
    return "\n".join(out)


# ==============================================================================
# 2. WESTERN KINETIC LYRIC FX ENGINE (BGR-NATIVE, BASELINE-LOCKED GLYPHS)
# ==============================================================================
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t) - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - clamp01(t)) ** 3


def smoothstep(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def parse_color_bgr(c: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if isinstance(c, (tuple, list)) and len(c) >= 3:
        return int(c[0]), int(c[1]), int(c[2])
    if isinstance(c, str):
        c = c.strip().lower()
        palette_bgr = {
            "white": (255, 255, 255),
            "cream": (222, 244, 255),
            "silver": (236, 228, 220),
            "black": (14, 12, 16),
            "iron": (24, 22, 28),
            "midnight": (72, 34, 20),
            "moon_cyan": (255, 232, 165),
            "ice_blue": (255, 225, 165),
            "cyber_cyan": (255, 240, 0),
            "gold": (42, 206, 255),
            "amber": (35, 162, 255),
            "copper": (48, 92, 205),
            "crimson": (55, 38, 225),
            "tangerine": (25, 125, 255),
            "hot_pink": (145, 35, 255),
            "mint": (170, 245, 120),
            "neon_yellow": (35, 242, 255),
        }
        if c in palette_bgr:
            return palette_bgr[c]
        if c.startswith("#") and len(c) in (4, 7):
            s = c[1:]
            if len(s) == 3:
                s = "".join(ch * 2 for ch in s)
            r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            return b, g, r
    return default


def blend_bgra(bg: np.ndarray, fg: np.ndarray, x: int, y: int, opacity: float = 1.0) -> np.ndarray:
    """Fast tight-bbox int32-safe alpha blender (never overflows at a=255!)."""
    if opacity <= 0.002:
        return bg
    bh, bw = bg.shape[:2]
    fh, fw = fg.shape[:2]

    ys, xs = np.where(fg[..., 3] > 0)
    if len(xs) == 0:
        return bg
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    fg, x, y, fh, fw = fg[y0:y1, x0:x1], x + x0, y + y0, y1 - y0, x1 - x0

    x1_c, y1_c = max(0, x), max(0, y)
    x2_c, y2_c = min(bw, x + fw), min(bh, y + fh)
    if x2_c <= x1_c or y2_c <= y1_c:
        return bg

    fx1, fy1 = x1_c - x, y1_c - y
    fx2, fy2 = fx1 + (x2_c - x1_c), fy1 + (y2_c - y1_c)

    a = fg[fy1:fy2, fx1:fx2, 3:4].astype(np.int32)
    if opacity < 0.995:
        a = (a * int(round(opacity * 256.0))) >> 8
    a_adj = a + (a >> 7)
    inv_a = 256 - a_adj

    roi = bg[y1_c:y2_c, x1_c:x2_c, :3].astype(np.int32)
    fg_bgr = fg[fy1:fy2, fx1:fx2, :3].astype(np.int32)
    bg[y1_c:y2_c, x1_c:x2_c, :3] = np.clip((roi * inv_a + fg_bgr * a_adj) >> 8, 0, 255).astype(np.uint8)
    if bg.shape[2] == 4:
        bg_a = bg[y1_c:y2_c, x1_c:x2_c, 3:4].astype(np.int32)
        bg[y1_c:y2_c, x1_c:x2_c, 3:4] = np.clip(bg_a + ((a_adj * (256 - bg_a)) >> 8), 0, 255).astype(np.uint8)
    return bg


class FontManager:
    """Fetches Google Fonts .ttf once per family (handling single-weight & bold fonts cleanly)."""

    def __init__(self, cache_dir: str = FONTS_CACHE_DIR, allow_download: bool = True):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.allow_download = allow_download
        self.fonts: Dict[str, str] = {}
        self.failed_slugs: Set[str] = set()
        self.pil_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._index_local()
        self._sys_fallback = self._find_system_font()

    def _index_local(self):
        for p in list(self.dir.glob("*.ttf")) + list(self.dir.glob("*.otf")):
            if p.stat().st_size > 1000:
                slug = re.sub(r"[^a-z0-9]", "", p.stem.lower())
                self.fonts[slug] = str(p)

    @staticmethod
    def _find_system_font() -> str:
        for sys_path in [
            "/System/Library/Fonts/Supplemental/Rockwell.ttc",
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:\\Windows\\Fonts\\rockb.ttf",
            "C:\\Windows\\Fonts\\georgiab.ttf",
            "C:\\Windows\\Fonts\\impact.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
        ]:
            if os.path.exists(sys_path):
                return sys_path
        raise FileNotFoundError("No usable TrueType system font found.")

    def fetch(self, family: str) -> Optional[str]:
        slug = re.sub(r"[^a-z0-9]", "", family.lower())
        if slug in self.fonts:
            return self.fonts[slug]
        if not self.allow_download or slug in self.failed_slugs:
            return None

        headers = {"User-Agent": "Wget/1.21.3"}
        encoded = urllib.parse.quote(family)
        # Try bold weight first (Arvo, Oswald), then fallback to default 400 (Rye, Alfa Slab One)
        candidate_urls = [
            f"https://fonts.googleapis.com/css?family={encoded}:700",
            f"https://fonts.googleapis.com/css?family={encoded}:700,400",
            f"https://fonts.googleapis.com/css?family={encoded}",
        ]
        last_exc = None
        for url in candidate_urls:
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    css = resp.read().decode("utf-8", errors="ignore")
                links = re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+\.(?:ttf|otf))\)", css)
                if links:
                    dest = self.dir / f"{slug}.ttf"
                    with urllib.request.urlopen(urllib.request.Request(links[-1], headers=headers), timeout=4.0) as font_resp:
                        data = font_resp.read()
                    if len(data) > 1000:
                        dest.write_bytes(data)
                        self.fonts[slug] = str(dest)
                        print(f"[Fonts] Downloaded Google Font: {family} -> {dest}")
                        return str(dest)
            except Exception as exc:
                last_exc = exc

        print(f"[Fonts] Skipping '{family}' download ({last_exc}); using fallback font.")
        self.failed_slugs.add(slug)
        return None

    def prefetch_pack(self, families: Sequence[str]):
        if not self.allow_download:
            print(f"[Fonts] Offline mode -> using local/system font: {self._sys_fallback}")
            return
        missing = [
            f for f in families
            if re.sub(r"[^a-z0-9]", "", f.lower()) not in self.fonts
            and re.sub(r"[^a-z0-9]", "", f.lower()) not in self.failed_slugs
        ]
        if missing:
            print(f"[Fonts] Checking/fetching {len(missing)} Western Google Fonts (2.5s timeout)...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                list(ex.map(self.fetch, missing))

    def get_font_path(self, font_name: str = "Arvo") -> str:
        slug = re.sub(r"[^a-z0-9]", "", (font_name or "Arvo").lower())
        if slug in self.fonts:
            return self.fonts[slug]
        if self.allow_download and slug not in self.failed_slugs:
            path = self.fetch(font_name)
            if path:
                return path
        fallback = next(iter(self.fonts.values())) if self.fonts else self._sys_fallback
        self.fonts[slug] = fallback
        return fallback

    def get_pil(self, font_name: str, size: int) -> ImageFont.FreeTypeFont:
        path = self.get_font_path(font_name)
        key = (path, size)
        if key not in self.pil_cache:
            self.pil_cache[key] = ImageFont.truetype(path, size)
        return self.pil_cache[key]


class TextureEngine:
    """Vectorized BGR procedural shaders tailored for the Midnight Railroad & Western theme."""

    @staticmethod
    def render_bgr(style: str, h: int, w: int, t: float = 0.0, color: Any = "white") -> np.ndarray:
        h, w = max(1, int(h)), max(1, int(w))
        style = (style or "solid").lower()
        base_bgr = parse_color_bgr(color)
        if style == "solid":
            out = np.empty((h, w, 3), dtype=np.uint8)
            out[...] = base_bgr
            return out

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = yy / max(1.0, float(h - 1))
        nx = xx / max(1.0, float(w - 1))

        if style in ("silver_steel", "silver_static"):
            horizon = 0.50 + (0.025 * np.sin(nx * 5.0 + t * 2.0) if style == "silver_steel" else 0.0)
            above = ny < horizon
            bgr = np.zeros((h, w, 3), dtype=np.float32)
            t_sky = np.clip(ny / np.maximum(0.01, horizon), 0, 1)
            bgr[above] = np.stack([
                185.0 + 68.0 * t_sky[above],
                148.0 + 102.0 * t_sky[above],
                118.0 + 134.0 * t_sky[above],
            ], axis=-1)
            t_gnd = np.clip((ny - horizon) / np.maximum(0.01, 1.0 - horizon), 0, 1)
            bgr[~above] = np.stack([
                125.0 + 105.0 * t_gnd[~above],
                88.0 + 96.0 * t_gnd[~above],
                64.0 + 88.0 * t_gnd[~above],
            ], axis=-1)
            glare = np.exp(-((ny - horizon) ** 2) / 0.0018) * 195.0
            sweep = (
                np.exp(-((nx * 0.75 + ny * 0.35 - ((t * 0.65) % 1.35)) ** 2) / 0.008) * 145.0
                if style == "silver_steel" else 0.0
            )
            return np.clip(bgr + (glare + sweep)[..., None], 0, 255).astype(np.uint8)

        if style == "gold":
            horizon = 0.50
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([42.0 + 145.0 * ny, 185.0 + 70.0 * ny, np.full_like(ny, 255.0)], axis=-1),
                np.stack([22.0 + 42.0 * ny, 112.0 + 98.0 * ny, 224.0 - 38.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0018) * 185.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "copper_clay":
            horizon = 0.48
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([48.0 + 80.0 * ny, 128.0 + 95.0 * ny, 245.0 + 10.0 * ny], axis=-1),
                np.stack([28.0 + 25.0 * ny, 62.0 + 70.0 * ny, 178.0 - 30.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0022) * 155.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "electric_moon":
            pulse = 0.5 + 0.5 * np.sin(nx * 10.0 - t * 6.0 + ny * 4.0)
            bgr = np.stack([
                np.full_like(nx, 255.0),
                175.0 + 78.0 * pulse,
                95.0 + 145.0 * (pulse ** 2),
            ], axis=-1)
            return np.clip(bgr, 0, 255).astype(np.uint8)

        if style == "fire":
            v = (
                np.sin(xx * 0.05 + t * 3.5)
                + np.sin(yy * 0.06 + t * 5.5)
                + np.sin((xx + yy) * 0.04 + t * 4.2)
            ) / 3.0
            heat = np.clip(0.58 + 0.42 * v + (ny - 0.42) * 0.8, 0.0, 1.0)
            return np.stack([
                np.clip((heat - 0.68) * 3.5, 0, 1) * 255,
                np.clip((heat - 0.28) * 2.5, 0, 1) * 255,
                np.clip(heat * 3.0, 0, 1) * 255,
            ], axis=-1).astype(np.uint8)

        out = np.empty((h, w, 3), dtype=np.uint8)
        out[...] = base_bgr
        return out


class GlyphRenderer:
    """Renders baseline-locked BGRA sprites with cached masks, outlines, bevels & 3D extrusions."""

    def __init__(self, font_manager: FontManager):
        self.fm = font_manager
        self.mask_cache: Dict[Tuple[str, str, int], np.ndarray] = {}
        self.base_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, int]] = {}
        self.static_cache: Dict[Tuple[Any, ...], np.ndarray] = {}

    def measure_text(self, text: str, font_name: str, size: int) -> Tuple[int, int]:
        font = self.fm.get_pil(font_name, size)
        d = ImageDraw.Draw(Image.new("L", (8, 8)))
        b = d.textbbox((0, 0), text, font=font)
        return max(1, b[2] - b[0]), max(1, b[3] - b[1])

    def get_mask(self, text: str, font_name: str, size: int) -> np.ndarray:
        key = (text, font_name, size)
        if key in self.mask_cache:
            return self.mask_cache[key]

        font = self.fm.get_pil(font_name, size)
        lines = text.splitlines() or [text]
        d = ImageDraw.Draw(Image.new("L", (8, 8)))
        ascent, descent = font.getmetrics()
        pad_x = int(size * 0.42) + 14
        pad_y = max(16, int(size * 0.26))
        line_h = ascent + descent + int(size * 0.20)

        if len(lines) == 1:
            b = d.textbbox((0, 0), lines[0], font=font, anchor="ls")
            tw = max(1, b[2] - b[0])
            top_reach = max(ascent + 6, -b[1] + 4)
            bot_reach = max(descent + 4, b[3] + 4)
            w = tw + pad_x * 2
            h = top_reach + bot_reach + pad_y * 2
            baseline_y = pad_y + top_reach
            img = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(img)
            draw.text((pad_x - b[0], baseline_y), lines[0], font=font, fill=255, anchor="ls")
            arr = np.array(img, dtype=np.uint8)
            ys, xs = np.where(arr > 0)
            if len(xs) > 0:
                x0, x1 = max(0, int(xs.min()) - 12), min(w, int(xs.max()) + 13)
                arr = arr[:, x0:x1]
        else:
            line_boxes = [d.textbbox((0, 0), ln, font=font) for ln in lines]
            max_w = max(b[2] - b[0] for b in line_boxes) if line_boxes else 20
            w, h = max_w + pad_x * 2, line_h * len(lines) + pad_y * 2
            img = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(img)
            cy = pad_y
            for ln in lines:
                b = draw.textbbox((0, 0), ln, font=font)
                cx = pad_x + (max_w - (b[2] - b[0])) // 2 - b[0]
                draw.text((cx, cy - b[1]), ln, font=font, fill=255)
                cy += line_h
            arr = np.array(img, dtype=np.uint8)
            ys, xs = np.where(arr > 0)
            if len(xs) > 0:
                x0, x1 = max(0, int(xs.min()) - 12), min(w, int(xs.max()) + 13)
                y0, y1 = max(0, int(ys.min()) - 12), min(h, int(ys.max()) + 13)
                arr = arr[y0:y1, x0:x1]

        self.mask_cache[key] = arr
        return arr

    def _get_base_shell(
        self, text: str, font_name: str, size: int, outline_w: int, outline_color: Any, depth_3d: int, color_3d: Any
    ):
        bkey = (text, font_name, size, outline_w, str(outline_color), depth_3d, str(color_3d))
        if bkey in self.base_cache:
            return self.base_cache[bkey]

        mask = self.get_mask(text, font_name, size)
        h, w = mask.shape
        pad = max(outline_w + depth_3d + 12, 16)
        canvas = np.zeros((h + pad * 2, w + pad * 2, 4), dtype=np.uint8)
        cx, cy = pad, pad

        if outline_w > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outline_w * 2 + 1, outline_w * 2 + 1))
            out_mask = cv2.dilate(mask, k)
        else:
            out_mask = mask

        if depth_3d > 0:
            c3d = parse_color_bgr(color_3d)
            ext_layer = np.dstack([np.full((h, w, 3), c3d, dtype=np.uint8), out_mask])
            for d in range(depth_3d, 0, -1):
                blend_bgra(canvas, ext_layer, cx + d, cy + d)

        if outline_w > 0:
            oc = parse_color_bgr(outline_color)
            blend_bgra(canvas, np.dstack([np.full((h, w, 3), oc, dtype=np.uint8), out_mask]), cx, cy)

        res = (canvas, mask, pad)
        self.base_cache[bkey] = res
        return res

    def render_glyph(
        self,
        text: str,
        font_name: str = "Arvo",
        size: int = 58,
        fill_style: str = "solid",
        color: Any = "cream",
        outline_w: int = 5,
        outline_color: Any = "iron",
        depth_3d: int = 0,
        color_3d: Any = "copper",
        t: float = 0.0,
        bevel: bool = True,
    ) -> np.ndarray:
        is_static = (fill_style in ("solid", "gold", "copper_clay", "silver_static"))
        if is_static:
            skey = (text, font_name, size, fill_style, str(color), outline_w, str(outline_color), depth_3d, str(color_3d), bevel)
            if skey in self.static_cache:
                return self.static_cache[skey]

        base_shell, mask, pad = self._get_base_shell(
            text, font_name, size, outline_w, outline_color, depth_3d, color_3d
        )
        canvas = base_shell.copy()
        h, w = mask.shape

        fill = TextureEngine.render_bgr(fill_style, h, w, t, color=color)
        if bevel:
            er = cv2.erode(mask, np.ones((3, 3), np.uint8))
            diff = np.clip(mask.astype(np.float32) - np.roll(er, (2, 2), (0, 1)), 0, 255)
            fill = np.clip(fill.astype(np.float32) + diff[..., None] * 0.35, 0, 255).astype(np.uint8)

        blend_bgra(canvas, np.dstack([fill, mask]), pad, pad)
        if is_static:
            self.static_cache[skey] = canvas
        return canvas


class PostFX:
    """Fast BGR post-effects: chromatic split, moon/ember glow, shockwaves, glints."""

    @staticmethod
    def chromatic(bgra: np.ndarray, shift: int = 4) -> np.ndarray:
        if shift <= 0 or bgra.shape[1] < 16:
            return bgra
        out = bgra.copy()
        s = min(bgra.shape[1] // 6, shift)
        out[:, s:, 0] = np.maximum(out[:, s:, 0], bgra[:, :-s, 0])
        out[:, :-s, 2] = np.maximum(out[:, :-s, 2], bgra[:, s:, 2])
        return out

    @staticmethod
    def glow(bg: np.ndarray, alpha_mask: np.ndarray, x: int, y: int, color: Any = "gold", radius: int = 21) -> np.ndarray:
        col = np.array(parse_color_bgr(color), dtype=np.float32)
        k = radius | 1
        blurred = cv2.GaussianBlur(alpha_mask, (k, k), 0).astype(np.float32) / 255.0
        glow_bgr = np.clip(blurred[..., None] * col, 0, 255).astype(np.uint8)
        return blend_bgra(bg, np.dstack([glow_bgr, (blurred * 195).astype(np.uint8)]), x, y)

    @staticmethod
    def shockwave(bg: np.ndarray, cx: int, cy: int, progress: float, max_r: int = 190, color: Any = "gold"):
        if not (0.0 <= progress <= 1.0):
            return
        r = max(2, int(max_r * ease_out_cubic(progress)))
        alpha = (1.0 - progress) ** 1.5
        thick = max(2, int(6 * (1.0 - progress)))
        b, g, red = parse_color_bgr(color)
        col = (int(b * alpha), int(g * alpha), int(red * alpha))
        cv2.circle(bg, (cx, cy), r, col, thick, cv2.LINE_AA)

    @staticmethod
    def glints(bg: np.ndarray, pts: Sequence[Tuple[int, int]], t: float):
        for idx, (px, py) in enumerate(pts):
            pulse = max(0.0, math.sin(t * 8.5 + idx * 1.9)) ** 3
            if pulse < 0.25:
                continue
            sz = int(6 + 11 * pulse)
            c = (int(200 + 55 * pulse), 255, 255)
            cv2.line(bg, (px - sz, py), (px + sz, py), c, 2, cv2.LINE_AA)
            cv2.line(bg, (px, py - sz), (px, py + sz), c, 2, cv2.LINE_AA)
            cv2.circle(bg, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)


class AudioEnvelope:
    """Extracts per-frame normalized bass energy straight via FFmpeg with crisp attack/decay."""

    def __init__(self, audio_path: Optional[str] = None, fps: float = FPS):
        self.fps = fps
        self.energy = np.zeros(1, dtype=np.float32)
        if audio_path and os.path.exists(audio_path):
            sr = 22050
            samples = decode_audio_ffmpeg(audio_path, sr=sr, channels=1)[0]
            hop = int(sr / self.fps)
            n_steps = max(1, len(samples) // hop)
            energy = np.zeros(n_steps, dtype=np.float32)
            win = np.hanning(1024).astype(np.float32)
            for i in range(n_steps):
                seg = samples[i * hop:i * hop + 1024]
                if len(seg) == 1024:
                    spec = np.abs(np.fft.rfft(seg * win))
                    energy[i] = float(np.mean(spec[:12]))
            top = float(np.percentile(energy, 95)) or 1.0
            raw = np.clip(energy / top, 0.0, 1.0)
            sm = np.zeros_like(raw)
            cur = 0.0
            for i in range(n_steps):
                val = float(raw[i])
                cur = val if val > cur else cur * 0.80 + val * 0.20
                sm[i] = cur
            self.energy = sm

    def pulse(self, t: float) -> float:
        idx = min(len(self.energy) - 1, max(0, int(t * self.fps)))
        return float(self.energy[idx])


# ==============================================================================
# 3. WESTBOUND STEAM LOCOMOTIVE, 6-BIOME PARALLAX & TROUBADOUR ANIMATION
# ==============================================================================
def rot_pt(px: float, py: float, cx: float, cy: float, angle: float) -> Tuple[float, float]:
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = px - cx, py - cy
    return (cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)


def rot_pts(pts, cx: float, cy: float, angle: float) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for px, py in pts:
        dx, dy = px - cx, py - cy
        out.append([int(round(cx + dx * ca - dy * sa)), int(round(cy + dx * sa + dy * ca))])
    return np.array(out, dtype=np.int32)


def blend_sprite(dst: np.ndarray, sprite_bgr: np.ndarray, sprite_alpha: np.ndarray, cx: float, cy: float, alpha_mul: float = 1.0):
    sh, sw = sprite_alpha.shape[:2]
    x1 = int(round(cx - sw * 0.5))
    y1 = int(round(cy - sh * 0.5))
    x2, y2 = x1 + sw, y1 + sh

    if x2 <= 0 or y2 <= 0 or x1 >= dst.shape[1] or y1 >= dst.shape[0]:
        return

    sx1, sy1 = max(0, -x1), max(0, -y1)
    sx2, sy2 = sw - max(0, x2 - dst.shape[1]), sh - max(0, y2 - dst.shape[0])
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

    roi = dst[dy1:dy2, dx1:dx2]
    sb = sprite_bgr[sy1:sy2, sx1:sx2]
    sa = sprite_alpha[sy1:sy2, sx1:sx2]
    if alpha_mul != 1.0:
        sa = sa * alpha_mul

    blended = roi.astype(np.float32) * (1.0 - sa) + sb.astype(np.float32) * sa
    dst[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)


def build_midnight_sky() -> Tuple[np.ndarray, List[Tuple[int, int, int, float]]]:
    sky = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    sky_h = 628
    top_col = np.array([38.0, 15.0, 10.0], dtype=np.float32)
    mid_col = np.array([78.0, 42.0, 24.0], dtype=np.float32)
    hor_col = np.array([122.0, 84.0, 58.0], dtype=np.float32)

    t_arr = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)[:, None]
    rows = np.zeros((sky_h, 1, 3), dtype=np.float32)
    up = (t_arr < 0.55).flatten()
    tu = t_arr[up] / 0.55
    tl = (t_arr[~up] - 0.55) / 0.45
    rows[up, 0, :] = top_col * (1.0 - tu) + mid_col * tu
    rows[~up, 0, :] = mid_col * (1.0 - tl) + hor_col * tl
    sky_full = np.repeat(rows, WIDTH, axis=1)

    mx, my = 1138.0, 108.0
    yy, xx = np.mgrid[0:sky_h, 0:WIDTH].astype(np.float32)
    dist = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    halo1 = np.exp(-(dist ** 2) / (2.0 * 148.0 ** 2))[:, :, None]
    halo2 = np.exp(-(dist ** 2) / (2.0 * 56.0 ** 2))[:, :, None]
    moon_glow = np.array([218.0, 206.0, 185.0], dtype=np.float32)
    moon_core = np.array([250.0, 246.0, 238.0], dtype=np.float32)
    sky_full = sky_full * (1.0 - 0.36 * halo1) + moon_glow * (0.36 * halo1)
    sky_full = sky_full * (1.0 - 0.58 * halo2) + moon_core * (0.58 * halo2)
    sky[:sky_h] = np.clip(sky_full, 0, 255).astype(np.uint8)

    cv2.circle(sky, (int(mx), int(my)), 33, (242, 240, 232), -1, cv2.LINE_AA)
    cv2.circle(sky, (int(mx) - 9, int(my) - 6), 8, (218, 216, 208), -1, cv2.LINE_AA)
    cv2.circle(sky, (int(mx) + 11, int(my) + 7), 6, (214, 212, 204), -1, cv2.LINE_AA)
    cv2.circle(sky, (int(mx) - 2, int(my) + 14), 5, (220, 218, 210), -1, cv2.LINE_AA)

    rng = np.random.default_rng(999)
    twinkle_stars: List[Tuple[int, int, int, float]] = []
    for idx in range(135):
        sx = int(rng.integers(10, WIDTH - 10))
        sy = int(rng.integers(8, 305))
        if math.hypot(sx - mx, sy - my) < 54:
            continue
        br = int(rng.integers(145, 255))
        tint = (br, br - int(rng.integers(0, 16)), br - int(rng.integers(0, 26)))
        r = 2 if rng.random() > 0.85 else 1
        cv2.circle(sky, (sx, sy), r, tint, -1, cv2.LINE_AA)
        if idx % 5 == 0:
            twinkle_stars.append((sx, sy, r + 1, float(rng.uniform(0.0, 6.28))))

    # Ballast roadbed below rail_y=626
    cv2.rectangle(sky, (0, RAIL_Y), (WIDTH, HEIGHT), (24, 22, 28), -1)
    cv2.rectangle(sky, (0, RAIL_Y + 6), (WIDTH, HEIGHT), (18, 17, 22), -1)
    return sky, twinkle_stars


def build_golden_shore_glow() -> np.ndarray:
    """Warm amber-gold dawn horizon band blended smoothly during the final coastal shore verses."""
    glow = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    yy = np.arange(HEIGHT, dtype=np.float32)[:, None]
    band = np.exp(-((yy - 445.0) ** 2) / (2.0 * 95.0 ** 2))
    glow[:, :, 0] = np.clip(band * 28.0, 0, 255).astype(np.uint8)
    glow[:, :, 1] = np.clip(band * 88.0, 0, 255).astype(np.uint8)
    glow[:, :, 2] = np.clip(band * 165.0, 0, 255).astype(np.uint8)
    return glow


def build_cloud_sprite(w, h, puffs, base_col=(72, 54, 48), shade_col=(46, 34, 32)):
    pad = 18
    cw, ch = w + 2 * pad, h + 2 * pad
    bgr = np.zeros((ch, cw, 3), dtype=np.uint8)
    alpha = np.zeros((ch, cw), dtype=np.float32)
    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad + 5), (rx, ry), 0, 0, 360, shade_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad + 5), (rx, ry), 0, 0, 360, 0.72, -1, cv2.LINE_AA)
    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad), (rx, ry), 0, 0, 360, base_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad), (rx, ry), 0, 0, 360, 0.85, -1, cv2.LINE_AA)
    bgr = cv2.GaussianBlur(bgr, (15, 15), 4.5)
    alpha = cv2.GaussianBlur(alpha, (19, 19), 5.5)[:, :, None]
    return bgr, alpha


def build_smoke_sprites(sizes=(26, 36, 48, 62, 78)):
    sprites = []
    for size in sizes:
        bgr = np.empty((size, size, 3), dtype=np.uint8)
        bgr[...] = (212, 206, 202)
        alpha = np.zeros((size, size), dtype=np.float32)
        cv2.circle(alpha, (size // 2, size // 2), size // 3, 1.0, -1, cv2.LINE_AA)
        k = max(9, (size // 3) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), size / 8.5)[:, :, None]
        sprites.append((bgr, alpha))
    return sprites


def _make_strip():
    return np.zeros((STRIP_H, TILE_W * 2, 3), dtype=np.uint8), np.zeros((STRIP_H, TILE_W * 2), dtype=np.uint8)


def _draw_periodic_ridge(bgr, mask, y_base, amp1, amp2, freq1, freq2, ph1, ph2, color, rim_color=None):
    xs = np.arange(TILE_W * 2, dtype=np.float32)
    tau = 2.0 * math.pi / TILE_W
    ys = y_base - amp1 * np.sin(freq1 * tau * xs + ph1) - amp2 * np.cos(freq2 * tau * xs + ph2)
    pts = np.vstack([
        np.column_stack([xs, ys]),
        np.array([[TILE_W * 2 - 1, STRIP_H - 1], [0, STRIP_H - 1]], dtype=np.float32),
    ]).astype(np.int32)
    cv2.fillPoly(bgr, [pts], color, cv2.LINE_AA)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    if rim_color is not None:
        cv2.polylines(bgr, [np.column_stack([xs, ys]).astype(np.int32)], False, rim_color, 2, cv2.LINE_AA)


def _stamp_tiled(draw_fn):
    for sh in (-TILE_W, 0, TILE_W, TILE_W * 2):
        draw_fn(sh)


def build_all_6_biomes():
    """Creates 6 seamless 2560px dual-layer parallax biomes matching the song's westward route."""
    biomes = []

    # Stage 0: Rail Yard & Town Departure
    f0, fm0 = _make_strip()
    _draw_periodic_ridge(f0, fm0, 265, 10, 5, 2, 4, 0.2, 1.0, (56, 44, 42))

    def s0_far(sh):
        for bx, bw, bh in [(160, 85, 58), (255, 65, 48), (580, 95, 64), (960, 75, 52)]:
            x = bx + sh
            if -120 < x < TILE_W * 2 + 120:
                cv2.rectangle(f0, (x, 272 - bh), (x + bw, 285), (48, 38, 38), -1)
                cv2.rectangle(fm0, (x, 272 - bh), (x + bw, 285), 255, -1)
                for wx in range(x + 12, x + bw - 12, 18):
                    cv2.rectangle(f0, (wx, 272 - bh + 14), (wx + 7, 272 - bh + 26), (92, 148, 205), -1)
        sx = 460 + sh
        if -80 < sx < TILE_W * 2 + 80:
            pts = np.array([[sx - 14, 265], [sx, 185], [sx + 14, 265]], dtype=np.int32)
            cv2.fillPoly(f0, [pts], (46, 36, 36))
            cv2.fillPoly(fm0, [pts], 255)
    _stamp_tiled(s0_far)

    m0, mm0 = _make_strip()
    _draw_periodic_ridge(m0, mm0, 355, 7, 4, 3, 6, 0.9, 0.3, (36, 32, 34))

    def s0_mid(sh):
        wx = 330 + sh
        if -120 < wx < TILE_W * 2 + 120:
            for lx in (-22, -7, 7, 22):
                cv2.line(m0, (wx + lx, 365), (wx + int(lx * 0.7), 275), (32, 30, 36), 4)
                cv2.line(mm0, (wx + lx, 365), (wx + int(lx * 0.7), 275), 255, 4)
            cv2.rectangle(m0, (wx - 28, 228), (wx + 28, 275), (48, 46, 56), -1)
            cv2.rectangle(mm0, (wx - 28, 228), (wx + 28, 275), 255, -1)
            roof = np.array([[wx - 34, 228], [wx + 34, 228], [wx, 208]], dtype=np.int32)
            cv2.fillPoly(m0, [roof], (36, 36, 44))
            cv2.fillPoly(mm0, [roof], 255)
        gx = 880 + sh
        if -120 < gx < TILE_W * 2 + 120:
            cv2.line(m0, (gx, 372), (gx, 185), (40, 42, 50), 5)
            cv2.line(mm0, (gx, 372), (gx, 185), 255, 5)
            cv2.line(m0, (gx - 28, 198), (gx + 28, 198), (40, 42, 50), 4)
            cv2.line(mm0, (gx - 28, 198), (gx + 28, 198), 255, 4)
            cv2.circle(m0, (gx - 18, 198), 5, (75, 240, 115), -1)
            cv2.circle(mm0, (gx - 18, 198), 5, 255, -1)
            cv2.circle(m0, (gx + 18, 198), 5, (45, 180, 255), -1)
            cv2.circle(mm0, (gx + 18, 198), 5, 255, -1)
    _stamp_tiled(s0_mid)
    biomes.append(((f0, fm0), (m0, mm0)))

    # Stage 1: Red Clay Canyons, Mesas & Cottonwoods
    f1, fm1 = _make_strip()
    _draw_periodic_ridge(f1, fm1, 278, 16, 8, 2, 5, 0.4, 1.3, (50, 56, 94), rim_color=(96, 108, 152))

    def s1_far(sh):
        for mx, mw, mh in [(200, 195, 115), (670, 235, 132), (1050, 175, 102)]:
            x = mx + sh
            if -260 < x < TILE_W * 2 + 260:
                by = 290
                pts = np.array([
                    [x - mw // 2 - 44, by], [x - mw // 2 + 18, by - mh],
                    [x + mw // 2 - 18, by - mh], [x + mw // 2 + 44, by],
                ], dtype=np.int32)
                cv2.fillPoly(f1, [pts], (46, 54, 96), cv2.LINE_AA)
                cv2.fillPoly(fm1, [pts], 255, cv2.LINE_AA)
                cv2.line(f1, (x - mw // 2 + 18, by - mh), (x + mw // 2 - 18, by - mh), (124, 132, 174), 2, cv2.LINE_AA)
    _stamp_tiled(s1_far)

    m1, mm1 = _make_strip()
    _draw_periodic_ridge(m1, mm1, 355, 11, 5, 3, 7, 0.8, 2.0, (34, 38, 66))

    def s1_mid(sh):
        for cx, ch in [(160, 74), (560, 68), (940, 78)]:
            x = cx + sh
            if -120 < x < TILE_W * 2 + 120:
                cv2.line(m1, (x, 365), (x, 365 - ch), (28, 36, 46), 6)
                cv2.line(mm1, (x, 365), (x, 365 - ch), 255, 6)
                for ox, oy, rx, ry in [(-18, -ch, 24, 18), (18, -ch + 4, 22, 16), (0, -ch - 14, 27, 20)]:
                    cv2.ellipse(m1, (x + ox, 365 + oy), (rx, ry), 0, 0, 360, (36, 56, 48), -1, cv2.LINE_AA)
                    cv2.ellipse(mm1, (x + ox, 365 + oy), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
        for sx in (360, 770, 1150):
            x = sx + sh
            if -80 < x < TILE_W * 2 + 80:
                cv2.line(m1, (x, 368), (x, 305), (30, 44, 38), 6, cv2.LINE_AA)
                cv2.line(mm1, (x, 368), (x, 305), 255, 6, cv2.LINE_AA)
                cv2.polylines(m1, [np.array([[x, 336], [x - 14, 336], [x - 14, 316]], dtype=np.int32)], False, (30, 44, 38), 4, cv2.LINE_AA)
                cv2.polylines(mm1, [np.array([[x, 336], [x - 14, 336], [x - 14, 316]], dtype=np.int32)], False, 255, 4, cv2.LINE_AA)
                cv2.polylines(m1, [np.array([[x, 326], [x + 13, 326], [x + 13, 310]], dtype=np.int32)], False, (30, 44, 38), 4, cv2.LINE_AA)
                cv2.polylines(mm1, [np.array([[x, 326], [x + 13, 326], [x + 13, 310]], dtype=np.int32)], False, 255, 4, cv2.LINE_AA)
    _stamp_tiled(s1_mid)
    biomes.append(((f1, fm1), (m1, mm1)))

    # Stage 2: Kansas Cornfields & Prairie
    f2, fm2 = _make_strip()
    _draw_periodic_ridge(f2, fm2, 285, 14, 6, 2, 4, 0.3, 1.8, (54, 48, 44), rim_color=(98, 92, 86))

    def s2_far(sh):
        bx = 420 + sh
        if -120 < bx < TILE_W * 2 + 120:
            pts = np.array([[bx - 34, 285], [bx - 34, 246], [bx - 18, 224], [bx + 18, 224], [bx + 34, 246], [bx + 34, 285]], dtype=np.int32)
            cv2.fillPoly(f2, [pts], (42, 38, 48))
            cv2.fillPoly(fm2, [pts], 255)
        wx = 910 + sh
        if -100 < wx < TILE_W * 2 + 100:
            cv2.line(f2, (wx - 12, 285), (wx, 200), (48, 46, 52), 2)
            cv2.line(fm2, (wx - 12, 285), (wx, 200), 255, 2)
            cv2.line(f2, (wx + 12, 285), (wx, 200), (48, 46, 52), 2)
            cv2.line(fm2, (wx + 12, 285), (wx, 200), 255, 2)
            cv2.circle(f2, (wx, 198), 16, (72, 72, 80), 2, cv2.LINE_AA)
            cv2.circle(fm2, (wx, 198), 16, 255, 2, cv2.LINE_AA)
    _stamp_tiled(s2_far)

    m2, mm2 = _make_strip()
    _draw_periodic_ridge(m2, mm2, 355, 6, 3, 4, 8, 0.2, 1.1, (32, 38, 34))

    def s2_mid(sh):
        for cx in range(16, TILE_W, 24):
            x = cx + sh
            if -30 < x < TILE_W * 2 + 30:
                h_stalk = 44 + (cx % 19)
                lean = ((cx * 7) % 9) - 4
                cv2.line(m2, (x, 360), (x + lean, 360 - h_stalk), (34, 48, 38), 2, cv2.LINE_AA)
                cv2.line(mm2, (x, 360), (x + lean, 360 - h_stalk), 255, 2, cv2.LINE_AA)
                cv2.line(m2, (x + lean, 360 - h_stalk + 14), (x + lean - 8, 360 - h_stalk + 22), (42, 58, 46), 1, cv2.LINE_AA)
                cv2.line(mm2, (x + lean, 360 - h_stalk + 14), (x + lean - 8, 360 - h_stalk + 22), 255, 1, cv2.LINE_AA)
                cv2.line(m2, (x + lean, 360 - h_stalk + 16), (x + lean + 8, 360 - h_stalk + 24), (42, 58, 46), 1, cv2.LINE_AA)
                cv2.line(mm2, (x + lean, 360 - h_stalk + 16), (x + lean + 8, 360 - h_stalk + 24), 255, 1, cv2.LINE_AA)
    _stamp_tiled(s2_mid)
    biomes.append(((f2, fm2), (m2, mm2)))

    # Stage 3: Rocky Mountains & Silver Mist
    f3, fm3 = _make_strip()

    def s3_far(sh):
        peaks = [(110, 145), (290, 195), (490, 165), (710, 215), (920, 175), (1120, 200)]
        for px, ph in peaks:
            x = px + sh
            if -240 < x < TILE_W * 2 + 240:
                by = 325
                pts = np.array([[x - 165, by], [x, by - ph], [x + 165, by]], dtype=np.int32)
                cv2.fillPoly(f3, [pts], (68, 52, 46), cv2.LINE_AA)
                cv2.fillPoly(fm3, [pts], 255, cv2.LINE_AA)
                snow = np.array([
                    [x, by - ph], [x + 115, by - int(ph * 0.30)],
                    [x + 38, by - int(ph * 0.42)], [x + 18, by - int(ph * 0.25)], [x - 14, by - int(ph * 0.45)],
                ], dtype=np.int32)
                cv2.fillPoly(f3, [snow], (202, 192, 186), cv2.LINE_AA)
    _stamp_tiled(s3_far)

    m3, mm3 = _make_strip()
    _draw_periodic_ridge(m3, mm3, 338, 18, 9, 3, 7, 0.5, 1.4, (44, 38, 34))

    def s3_mid(sh):
        for tx in range(20, TILE_W, 42):
            x = tx + sh
            if -50 < x < TILE_W * 2 + 50:
                th = 52 + (tx % 27)
                pts = np.array([[x - 16, 360], [x, 360 - th], [x + 16, 360]], dtype=np.int32)
                cv2.fillPoly(m3, [pts], (28, 34, 30), cv2.LINE_AA)
                cv2.fillPoly(mm3, [pts], 255, cv2.LINE_AA)
    _stamp_tiled(s3_mid)
    biomes.append(((f3, fm3), (m3, mm3)))

    # Stage 4: Mojave Moonlight & Highway Ghosts
    f4, fm4 = _make_strip()
    _draw_periodic_ridge(f4, fm4, 275, 22, 10, 2, 5, 1.1, 0.2, (58, 48, 62), rim_color=(115, 102, 128))

    m4, mm4 = _make_strip()
    _draw_periodic_ridge(m4, mm4, 335, 10, 5, 3, 6, 0.4, 1.6, (38, 36, 48))
    cv2.rectangle(m4, (0, 306), (TILE_W * 2, 322), (48, 48, 56), -1)
    cv2.rectangle(mm4, (0, 306), (TILE_W * 2, 322), 255, -1)
    for dx in range(0, TILE_W * 2, 64):
        cv2.line(m4, (dx, 314), (dx + 28, 314), (112, 138, 165), 2)

    def s4_mid(sh):
        for jx in (140, 520, 860, 1140):
            x = jx + sh
            if -80 < x < TILE_W * 2 + 80:
                cv2.line(m4, (x, 358), (x, 294), (26, 28, 34), 5)
                cv2.line(mm4, (x, 358), (x, 294), 255, 5)
                cv2.line(m4, (x, 318), (x - 16, 300), (26, 28, 34), 4)
                cv2.line(mm4, (x, 318), (x - 16, 300), 255, 4)
                cv2.line(m4, (x, 312), (x + 15, 296), (26, 28, 34), 4)
                cv2.line(mm4, (x, 312), (x + 15, 296), 255, 4)
    _stamp_tiled(s4_mid)
    biomes.append(((f4, fm4), (m4, mm4)))

    # Stage 5: Coastal Ridge, Ocean Roar & Golden Shore
    f5, fm5 = _make_strip()
    cv2.rectangle(f5, (0, 245), (TILE_W * 2, STRIP_H), (78, 56, 42), -1)
    cv2.rectangle(fm5, (0, 245), (TILE_W * 2, STRIP_H), 255, -1)
    rng = np.random.default_rng(77)
    for wy in range(252, 370, 9):
        for _ in range(18):
            wx = int(rng.integers(0, TILE_W))
            wl = int(rng.integers(24, 72))
            col = (145, 198, 245) if wy < 290 else (188, 178, 168)
            for sh in (-TILE_W, 0, TILE_W, TILE_W * 2):
                if -100 < wx + sh < TILE_W * 2 + 100:
                    cv2.line(f5, (wx + sh, wy), (wx + sh + wl, wy), col, 2, cv2.LINE_AA)

    m5, mm5 = _make_strip()
    _draw_periodic_ridge(m5, mm5, 345, 28, 12, 2, 4, 0.8, 2.2, (36, 40, 48), rim_color=(98, 128, 158))
    biomes.append(((f5, fm5), (m5, mm5)))

    return biomes


def build_train_chassis(fm: FontManager) -> Tuple[int, int, int, int, np.ndarray, np.ndarray]:
    """Pre-renders the crisp Locomotive #9 + Coal Tender + Western Observation Coach chassis."""
    bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    alpha = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    def poly(pts, col):
        arr = np.array(pts, dtype=np.int32)
        cv2.fillPoly(bgr, [arr], col, cv2.LINE_AA)
        cv2.fillPoly(alpha, [arr], 255, cv2.LINE_AA)

    def rect(x1, y1, x2, y2, col):
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(alpha, (x1, y1), (x2, y2), 255, -1)

    def line(p1, p2, col, th=2):
        cv2.line(bgr, p1, p2, col, th, cv2.LINE_AA)
        cv2.line(alpha, p1, p2, 255, th, cv2.LINE_AA)

    # 1. Undercarriage & drawbars
    rect(224, 524, 634, 566, (30, 32, 40))
    rect(630, 546, 652, 555, (48, 52, 60))
    rect(646, 554, 832, 580, (28, 30, 38))
    rect(828, 546, 850, 555, (48, 52, 60))
    rect(844, 556, 1240, 582, (28, 30, 38))
    rect(936, 578, 1020, 594, (36, 38, 46))

    # 2. Iron Cowcatcher / Pilot
    poly([(164, 622), (226, 564), (226, 622)], (30, 30, 38))
    for k in range(6):
        tk = k / 5.0
        px = int(170 + tk * 52)
        py = int(620 - tk * 48)
        line((px, py), (224, 620), (54, 56, 134), 3)
    rect(216, 548, 232, 568, (44, 42, 118))
    rect(198, 552, 218, 564, (58, 62, 70))

    # 3. Boiler cylindrical shading + smokebox
    for y in range(424, 529):
        ny = (y - 424) / 104.0
        if ny < 0.20:
            s = ny / 0.20
            c = (
                int(90 + 48 * (1 - abs(s - 0.5) * 2)),
                int(82 + 44 * (1 - abs(s - 0.5) * 2)),
                int(78 + 42 * (1 - abs(s - 0.5) * 2)),
            )
        elif ny < 0.72:
            s = (ny - 0.20) / 0.52
            c = (int(66 - 24 * s), int(58 - 20 * s), int(54 - 16 * s))
        else:
            s = (ny - 0.72) / 0.28
            c = (int(42 - 10 * s), int(38 - 8 * s), int(38 - 4 * s))
        line((298, y), (522, y), c, 1)

    for y in range(424, 529):
        ny = (y - 424) / 104.0
        v = int(58 - 26 * ny + (26 if ny < 0.22 else 0))
        line((224, y), (298, y), (v + 4, v, v + 2), 1)

    cv2.ellipse(bgr, (224, 476), (12, 48), 0, 90, 270, (48, 46, 52), -1, cv2.LINE_AA)
    cv2.ellipse(alpha, (224, 476), (12, 48), 0, 90, 270, 255, -1, cv2.LINE_AA)
    cv2.circle(bgr, (214, 476), 5, (72, 185, 232), -1, cv2.LINE_AA)
    cv2.circle(alpha, (214, 476), 5, 255, -1, cv2.LINE_AA)

    for bx in (300, 366, 434, 502):
        rect(bx - 2, 424, bx + 2, 528, (58, 172, 224))
        rect(bx - 2, 428, bx + 2, 444, (115, 218, 252))

    rect(224, 524, 524, 532, (98, 102, 112))
    line((238, 468), (520, 468), (68, 186, 236), 3)
    for sx in (242, 315, 392, 468):
        line((sx, 468), (sx, 480), (68, 186, 236), 2)

    # 4. Headlamp, Smokestack, Bell, Sand/Steam Domes, Brass Whistle
    rect(210, 398, 234, 426, (56, 152, 206))
    rect(206, 402, 212, 422, (165, 236, 255))

    poly([(256, 424), (261, 352), (275, 352), (280, 424)], (44, 42, 48))
    poly([(248, 340), (288, 340), (280, 354), (256, 354)], (38, 38, 44))
    rect(250, 340, 286, 345, (58, 154, 214))

    cv2.ellipse(bgr, (320, 412), (10, 13), 0, 180, 360, (66, 192, 242), -1, cv2.LINE_AA)
    cv2.ellipse(alpha, (320, 412), (10, 13), 0, 180, 360, 255, -1, cv2.LINE_AA)
    rect(310, 412, 330, 424, (66, 192, 242))

    for dx, dh, dw in [(368, 38, 20), (452, 44, 22)]:
        rect(dx - dw, 424 - dh, dx + dw, 424, (54, 50, 56))
        cv2.ellipse(bgr, (dx, 424 - dh), (dw, 14), 0, 180, 360, (78, 72, 78), -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (dx, 424 - dh), (dw, 14), 0, 180, 360, 255, -1, cv2.LINE_AA)
        rect(dx - dw, 420 - dh, dx + dw, 424 - dh, (64, 178, 228))

    rect(466, 364, 472, 384, (75, 206, 248))

    # 5. Engineer Cab
    rect(520, 384, 634, 556, (44, 42, 118))
    cv2.rectangle(bgr, (520, 384), (634, 556), (62, 174, 224), 2)
    poly([(510, 388), (526, 376), (638, 376), (646, 388)], (36, 36, 44))
    rect(546, 404, 602, 456, (88, 188, 248))
    cv2.ellipse(bgr, (574, 404), (28, 12), 0, 180, 360, (88, 188, 248), -1, cv2.LINE_AA)
    cv2.ellipse(alpha, (574, 404), (28, 12), 0, 180, 360, 255, -1, cv2.LINE_AA)
    cv2.circle(bgr, (568, 434), 10, (34, 42, 68), -1, cv2.LINE_AA)
    poly([(554, 456), (584, 456), (578, 438), (558, 438)], (34, 42, 68))
    cv2.rectangle(bgr, (546, 404), (602, 456), (64, 174, 224), 2)
    line((574, 392), (574, 456), (48, 52, 82), 2)

    # 6. Coal Tender
    poly([(654, 432), (674, 412), (710, 406), (748, 410), (788, 405), (824, 432)], (26, 26, 32))
    rect(646, 430, 832, 566, (40, 38, 108))
    rect(642, 426, 836, 434, (64, 174, 224))
    cv2.rectangle(bgr, (652, 440), (826, 558), (64, 174, 224), 2)

    # 7. Observation Coach + Open Veranda Deck
    rect(844, 404, 1076, 564, (44, 68, 36))
    rect(844, 496, 1076, 556, (44, 54, 96))
    rect(844, 494, 1076, 499, (64, 178, 228))
    poly([(836, 406), (850, 390), (1076, 390), (1080, 406)], (38, 40, 46))
    rect(874, 378, 1048, 392, (46, 48, 56))
    for wx in (868, 934, 1000):
        rect(wx, 426, wx + 50, 488, (96, 194, 250))
        cv2.ellipse(bgr, (wx + 25, 426), (25, 11), 0, 180, 360, (96, 194, 250), -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (wx + 25, 426), (25, 11), 0, 180, 360, 255, -1, cv2.LINE_AA)
        poly([(wx + 8, 486), (wx + 22, 486), (wx + 44, 428), (wx + 32, 428)], (232, 238, 248))
        cv2.rectangle(bgr, (wx, 426), (wx + 50, 488), (64, 176, 226), 2)

    poly([(1074, 412), (1080, 396), (1238, 396), (1246, 412)], (40, 42, 48))
    rect(1076, 556, 1242, 568, (54, 72, 102))
    line((1232, 412), (1232, 558), (62, 172, 222), 4)
    line((1080, 412), (1080, 558), (62, 172, 222), 3)
    rect(1214, 512, 1236, 558, (36, 38, 44))
    line((1212, 512), (1238, 512), (68, 182, 232), 3)

    # Gold railroad numbering ("9" & "NO. 9")
    pil_bgr = Image.fromarray(bgr)
    draw = ImageDraw.Draw(pil_bgr)
    f_big = fm.get_pil("Alfa Slab One", 46)
    f_med = fm.get_pil("Arvo", 24)
    draw.text((577, 510), "9", font=f_big, fill=(58, 205, 252), anchor="mm", stroke_width=2, stroke_fill=(20, 20, 28))
    draw.text((739, 500), "NO. 9", font=f_med, fill=(58, 205, 252), anchor="mm", stroke_width=2, stroke_fill=(20, 20, 28))
    bgr = np.array(pil_bgr, dtype=np.uint8)

    y1, y2, x1, x2 = 330, 630, 158, 1254
    return y1, y2, x1, x2, bgr[y1:y2, x1:x2].copy(), alpha[y1:y2, x1:x2].copy()


def make_headlight_cone() -> np.ndarray:
    h, w = 320, 220
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ox, oy = 208.0, 72.0
    dx = np.maximum(1.0, ox - xx)
    dy = yy - oy
    slope = dy / dx
    in_cone = np.exp(-((slope - 0.38) ** 2) / (2.0 * 0.24 ** 2))
    dist_fade = np.exp(-dx / 185.0) * (xx < ox)
    intensity = np.clip(in_cone * dist_fade * 0.85, 0.0, 1.0)
    cone = np.zeros((h, w, 3), dtype=np.uint8)
    cone[:, :, 0] = np.clip(intensity * 95.0, 0, 255).astype(np.uint8)
    cone[:, :, 1] = np.clip(intensity * 195.0, 0, 255).astype(np.uint8)
    cone[:, :, 2] = np.clip(intensity * 255.0, 0, 255).astype(np.uint8)
    return cone


def make_radial_glow(w: int, h: int, color_bgr: Tuple[int, int, int], sigma_x: float, sigma_y: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    g = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - cy) ** 2) / (2.0 * sigma_y ** 2)))
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.clip(g * color_bgr[c], 0, 255).astype(np.uint8)
    return out


def draw_spoked_wheel(img, cx, cy, r, ang, has_counterweight=False, rim_col=(52, 54, 128), hub_col=(60, 185, 235)):
    icx, icy = int(round(cx)), int(round(cy))
    cv2.circle(img, (icx, icy), r + 2, (24, 24, 28), -1, cv2.LINE_AA)
    cv2.circle(img, (icx, icy), r, (148, 154, 164), 2, cv2.LINE_AA)
    cv2.circle(img, (icx, icy), max(3, r - 3), rim_col, 4, cv2.LINE_AA)
    cv2.circle(img, (icx, icy), max(2, r - 6), (22, 24, 30), -1, cv2.LINE_AA)

    n_spokes = 10 if r >= 28 else 6
    inner_r = max(4, int(r * 0.24))
    outer_r = max(5, r - 5)
    for k in range(n_spokes):
        a = ang + k * (2.0 * math.pi / n_spokes)
        x1 = int(round(cx + inner_r * math.cos(a)))
        y1 = int(round(cy + inner_r * math.sin(a)))
        x2 = int(round(cx + outer_r * math.cos(a)))
        y2 = int(round(cy + outer_r * math.sin(a)))
        cv2.line(img, (x1, y1), (x2, y2), rim_col, 2 if r >= 25 else 1, cv2.LINE_AA)

    if has_counterweight:
        deg = math.degrees(ang + math.pi)
        cv2.ellipse(img, (icx, icy), (r - 6, r - 6), 0, deg - 48, deg + 48, (72, 74, 138), -1, cv2.LINE_AA)
        cv2.ellipse(img, (icx, icy), (int(r * 0.56), int(r * 0.56)), 0, deg - 55, deg + 55, (22, 24, 30), -1, cv2.LINE_AA)

    cv2.circle(img, (icx, icy), max(4, int(r * 0.25)), (92, 96, 106), -1, cv2.LINE_AA)
    cv2.circle(img, (icx, icy), max(2, int(r * 0.13)), hub_col, -1, cv2.LINE_AA)


def draw_cowboy_troubadour(img, base_x: int, base_y: int, t: float, beat: float, sing_open: float):
    """Animated singing cowboy troubadour on the observation deck with boots & sunburst guitar."""
    sway = 2.6 * math.sin(t * 2.8)
    bounce = 2.5 * beat + 1.4 * abs(math.sin(t * 5.6))
    tap = 3.2 * max(0.0, math.sin(t * 7.2)) * (0.4 + 0.6 * beat)

    bx = base_x + sway * 0.5
    hip_x = base_x + sway
    hip_y = base_y - 48.0 + bounce
    sh_y = hip_y - 36.0

    # Leather Western boots (front boot taps to the beat)
    cv2.line(img, (int(hip_x - 8), int(hip_y)), (int(bx - 12), base_y - 12), (96, 60, 44), 10, cv2.LINE_AA)
    cv2.line(img, (int(hip_x + 8), int(hip_y)), (int(bx + 12), int(base_y - 12 - tap)), (96, 60, 44), 10, cv2.LINE_AA)
    for fx, fy, d in [(bx - 12, base_y - 2, -1), (bx + 12, base_y - 2 - tap, 1)]:
        pts = np.array([
            [int(fx - 5), int(fy - 14)], [int(fx + 5), int(fy - 14)],
            [int(fx + 6 * d + 4), int(fy)], [int(fx - 6 * d - 4), int(fy)],
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], (38, 56, 86), cv2.LINE_AA)
        cv2.ellipse(img, (int(fx + 6 * d), int(fy)), (9, 4), 0, 0, 360, (32, 48, 76), -1, cv2.LINE_AA)

    # Ivory shirt + saddle-brown leather vest + belt buckle
    torso = np.array([
        [int(hip_x - 13), int(hip_y + 2)], [int(hip_x + 13), int(hip_y + 2)],
        [int(hip_x + 16), int(sh_y)], [int(hip_x - 16), int(sh_y)],
    ], dtype=np.int32)
    cv2.fillPoly(img, [torso], (216, 232, 242), cv2.LINE_AA)
    vest = np.array([
        [int(hip_x - 13), int(hip_y)], [int(hip_x - 4), int(hip_y)],
        [int(hip_x - 5), int(sh_y)], [int(hip_x - 15), int(sh_y)],
    ], dtype=np.int32)
    vest_r = np.array([
        [int(hip_x + 4), int(hip_y)], [int(hip_x + 13), int(hip_y)],
        [int(hip_x + 15), int(sh_y)], [int(hip_x + 5), int(sh_y)],
    ], dtype=np.int32)
    cv2.fillPoly(img, [vest], (46, 72, 114), cv2.LINE_AA)
    cv2.fillPoly(img, [vest_r], (46, 72, 114), cv2.LINE_AA)
    cv2.rectangle(img, (int(hip_x - 13), int(hip_y - 3)), (int(hip_x + 13), int(hip_y + 3)), (28, 38, 56), -1)
    cv2.ellipse(img, (int(hip_x), int(hip_y)), (4, 3), 0, 0, 360, (195, 210, 224), -1, cv2.LINE_AA)

    # Crimson neckerchief
    cv2.fillPoly(img, [np.array([
        [int(hip_x - 8), int(sh_y - 2)], [int(hip_x + 8), int(sh_y - 2)], [int(hip_x), int(sh_y + 11)]
    ], dtype=np.int32)], (42, 42, 178), cv2.LINE_AA)

    # Head + face + lyric-synced mouth
    hx, hy = int(round(hip_x)), int(round(sh_y - 16))
    cv2.line(img, (int(hip_x), int(sh_y)), (hx, hy + 8), (156, 186, 226), 8, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy), (11, 13), 0, 0, 360, (162, 192, 232), -1, cv2.LINE_AA)
    cv2.circle(img, (hx - 4, hy - 2), 1, (32, 34, 42), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 3, hy - 2), 1, (32, 34, 42), -1, cv2.LINE_AA)

    m_open = clamp01(sing_open)
    if m_open > 0.14:
        mh = max(2, int(round(2 + 3.5 * m_open)))
        cv2.ellipse(img, (hx - 1, hy + 6), (4, mh), 0, 0, 360, (44, 34, 78), -1, cv2.LINE_AA)
    else:
        cv2.line(img, (hx - 4, hy + 6), (hx + 2, hy + 6), (78, 56, 86), 2, cv2.LINE_AA)

    # Stetson Cowboy Hat with moonlit rim highlight
    brim = np.array([
        [hx - 23, hy - 5], [hx - 14, hy - 9], [hx + 14, hy - 9], [hx + 23, hy - 5],
        [hx + 12, hy - 4], [hx - 12, hy - 4],
    ], dtype=np.int32)
    crown = np.array([
        [hx - 11, hy - 8], [hx - 9, hy - 22], [hx - 3, hy - 20],
        [hx + 4, hy - 22], [hx + 11, hy - 8],
    ], dtype=np.int32)
    cv2.fillPoly(img, [crown], (42, 58, 86), cv2.LINE_AA)
    cv2.line(img, (hx - 10, hy - 10), (hx + 10, hy - 10), (34, 44, 138), 2, cv2.LINE_AA)
    cv2.fillPoly(img, [brim], (48, 66, 98), cv2.LINE_AA)
    cv2.line(img, (hx - 9, hy - 22), (hx + 4, hy - 22), (176, 188, 212), 1, cv2.LINE_AA)

    # Sunburst Acoustic Guitar angled across chest
    gcx, gcy = int(round(hip_x - 2)), int(round(sh_y + 22))
    cv2.line(img, (gcx + 6, gcy - 4), (gcx - 30, gcy - 20), (42, 54, 84), 5, cv2.LINE_AA)
    cv2.circle(img, (gcx - 32, gcy - 21), 3, (176, 184, 198), -1, cv2.LINE_AA)
    cv2.ellipse(img, (gcx + 12, gcy + 5), (14, 11), -24, 0, 360, (36, 78, 165), -1, cv2.LINE_AA)
    cv2.ellipse(img, (gcx - 2, gcy - 2), (11, 9), -24, 0, 360, (42, 92, 185), -1, cv2.LINE_AA)
    cv2.ellipse(img, (gcx + 12, gcy + 5), (9, 7), -24, 0, 360, (56, 146, 228), -1, cv2.LINE_AA)
    cv2.circle(img, (gcx + 3, gcy), 4, (24, 24, 30), -1, cv2.LINE_AA)
    cv2.line(img, (gcx - 26, gcy - 18), (gcx + 16, gcy + 7), (220, 228, 238), 1, cv2.LINE_AA)

    # Animated fretting left hand & strumming right hand
    fret_shift = 3.0 * math.sin(t * 3.1)
    sh_l = (int(hip_x - 14), int(sh_y + 4))
    hd_l = (int(gcx - 22 + fret_shift), int(gcy - 14))
    elb_l = (int((sh_l[0] + hd_l[0]) * 0.5 - 4), int((sh_l[1] + hd_l[1]) * 0.5 + 8))
    cv2.line(img, sh_l, elb_l, (212, 228, 238), 6, cv2.LINE_AA)
    cv2.line(img, elb_l, hd_l, (212, 228, 238), 5, cv2.LINE_AA)
    cv2.circle(img, hd_l, 3, (162, 192, 232), -1, cv2.LINE_AA)

    strum = (6.0 + 4.0 * beat) * math.sin(t * 14.5)
    sh_r = (int(hip_x + 14), int(sh_y + 4))
    hd_r = (int(gcx + 5), int(gcy + 1 + strum))
    elb_r = (int(hip_x + 22), int(sh_y + 18))
    cv2.line(img, sh_r, elb_r, (212, 228, 238), 6, cv2.LINE_AA)
    cv2.line(img, elb_r, hd_r, (212, 228, 238), 5, cv2.LINE_AA)
    cv2.circle(img, hd_r, 3, (162, 192, 232), -1, cv2.LINE_AA)


class WestboundSceneDirector:
    """Computes lyric-synced geographic biome transitions and reactive FX events."""

    def __init__(self, aligned_result: Dict[str, Any]):
        lines = aligned_result.get("lines", [])
        total_dur = max(15.0, float(aligned_result.get("metadata", {}).get("total_duration", 120.0)))

        def find_line_t(substrings: Sequence[str], default_frac: float) -> float:
            for ln in lines:
                txt = ln["text"].lower()
                if any(s in txt for s in substrings):
                    return float(ln["start"])
            return total_dur * default_frac

        t1 = find_line_t(["red clay", "canyon"], 0.16)
        t2 = find_line_t(["kansas", "cornfields"], 0.44)
        t3 = find_line_t(["rockies", "silver mist"], 0.53)
        t4 = find_line_t(["mojave", "highway pass"], 0.62)
        t5 = find_line_t(["ocean roar", "golden shore"], 0.71)

        # Guarantee strictly monotonic stage landmarks
        t1 = max(1.0, t1)
        t2 = max(t1 + 4.0, t2)
        t3 = max(t2 + 3.0, t3)
        t4 = max(t3 + 3.0, t4)
        t5 = max(t4 + 3.0, t5)
        self.landmarks = [0.0, t1, t2, t3, t4, t5]

        # Extract word-accurate reactive trigger timestamps
        self.whistle_times: List[float] = []
        self.spark_times: List[float] = []
        self.star_times: List[float] = []
        self.thunder_times: List[float] = []

        for ln in lines:
            for w in ln.get("words", []):
                wl = re.sub(r"[^a-z']+", "", w["word"].lower())
                ws = float(w["start"])
                if wl in ("whistle", "blows"):
                    self.whistle_times.append(ws)
                if wl in ("boiler's", "boilers", "sparks", "burning", "fly"):
                    self.spark_times.append(ws)
                if wl in ("shooting", "star"):
                    self.star_times.append(ws)
                if wl in ("thunder", "lightning"):
                    self.thunder_times.append(ws)

        self.total_dur = total_dur

    @staticmethod
    def _max_pulse(t: float, times: Sequence[float], attack: float = 0.15, hold: float = 0.7, decay: float = 1.1) -> float:
        best = 0.0
        for ev in times:
            dt = t - ev
            if 0.0 <= dt <= (attack + hold + decay):
                if dt < attack:
                    v = dt / max(1e-3, attack)
                elif dt < attack + hold:
                    v = 1.0
                else:
                    v = 1.0 - (dt - attack - hold) / max(1e-3, decay)
                if v > best:
                    best = v
        return clamp01(best)

    def stage_blend(self, t: float) -> Tuple[int, int, float]:
        """Returns (stage_a, stage_b, mix_b) with smooth 3.0-second crossfades."""
        fade = 3.0
        lms = self.landmarks
        for i in range(len(lms) - 1, 0, -1):
            if t >= lms[i]:
                dt = t - lms[i]
                if dt < fade:
                    return i - 1, i, smoothstep(dt / fade)
                return i, i, 0.0
        return 0, 0, 0.0

    def whistle_boost(self, t: float) -> float:
        return self._max_pulse(t, self.whistle_times, attack=0.12, hold=0.85, decay=1.2)

    def spark_boost(self, t: float) -> float:
        return self._max_pulse(t, self.spark_times, attack=0.10, hold=0.80, decay=1.2)

    def thunder_flash(self, t: float) -> float:
        return self._max_pulse(t, self.thunder_times, attack=0.05, hold=0.12, decay=0.45)

    def shooting_stars(self, t: float) -> List[Tuple[float, float, float]]:
        """Returns active shooting star streaks [(progress, x0, y0), ...]."""
        stars = []
        for idx, ev in enumerate(self.star_times):
            dt = t - ev
            if 0.0 <= dt <= 1.25:
                stars.append((dt / 1.25, 920.0 - (idx % 3) * 140.0, 58.0 + (idx % 2) * 32.0))
        # Periodic subtle ambient shooting star every 22s
        cyc = t % 22.0
        if 7.0 <= cyc <= 8.1:
            stars.append(((cyc - 7.0) / 1.1, 860.0, 68.0))
        return stars


# ==============================================================================
# 4. SCENE ASSETS BUILDER & PER-FRAME LOCOMOTIVE RENDERER
# ==============================================================================
def build_scene_assets(aligned_result: Dict[str, Any], fm: FontManager) -> Dict[str, Any]:
    sky_base, twinkle_stars = build_midnight_sky()
    shore_glow = build_golden_shore_glow()
    biomes = build_all_6_biomes()

    cloud_specs = [
        (170, 64, [(42, 40, 32, 18), (82, 30, 40, 24), (124, 40, 32, 18)]),
        (220, 74, [(48, 48, 38, 20), (96, 34, 46, 26), (146, 42, 38, 22), (176, 52, 28, 16)]),
        (145, 52, [(34, 34, 26, 15), (70, 24, 34, 20), (108, 34, 26, 15)]),
    ]
    cloud_sprites = [build_cloud_sprite(w, h, puffs) for w, h, puffs in cloud_specs]
    clouds = [
        {"x0": 120.0, "y0": 198.0, "spd": 26.0, "sprite": 0, "phase": 0.2},
        {"x0": 460.0, "y0": 236.0, "spd": 34.0, "sprite": 2, "phase": 1.6},
        {"x0": 780.0, "y0": 188.0, "spd": 22.0, "sprite": 1, "phase": 2.9},
        {"x0": 1110.0, "y0": 222.0, "spd": 30.0, "sprite": 0, "phase": 4.2},
    ]

    smoke_sprites = build_smoke_sprites((26, 36, 48, 62, 78))
    cy1, cy2, cx1, cx2, chassis_bgr, chassis_alpha = build_train_chassis(fm)
    headlight_cone = make_headlight_cone()
    firebox_glow = make_radial_glow(160, 100, (30, 115, 245), 42.0, 22.0)
    lantern_glow = make_radial_glow(130, 130, (75, 180, 248), 34.0, 34.0)

    rng = np.random.default_rng(909)
    sparks = [
        {
            "period": float(rng.uniform(0.95, 1.75)),
            "phase": float(rng.uniform(0.0, 1.0)),
            "vx": float(rng.uniform(220.0, 440.0)),
            "vy0": float(rng.uniform(-165.0, -70.0)),
            "grav": float(rng.uniform(110.0, 210.0)),
            "r": int(rng.integers(1, 4)),
            "is_firebox": (idx >= 24),
        }
        for idx in range(36)
    ]

    return {
        "sky_base": sky_base,
        "twinkle_stars": twinkle_stars,
        "shore_glow": shore_glow,
        "biomes": biomes,
        "cloud_sprites": cloud_sprites,
        "clouds": clouds,
        "smoke_sprites": smoke_sprites,
        "chassis_bbox": (cy1, cy2, cx1, cx2),
        "chassis_bgr": chassis_bgr,
        "chassis_alpha": chassis_alpha,
        "headlight_cone": headlight_cone,
        "firebox_glow": firebox_glow,
        "lantern_glow": lantern_glow,
        "sparks": sparks,
        "director": WestboundSceneDirector(aligned_result),
    }


def _blit_biome_layer(frame: np.ndarray, strip_bgr: np.ndarray, strip_mask: np.ndarray, off: int):
    cv2.copyTo(strip_bgr[:, off:off + WIDTH], strip_mask[:, off:off + WIDTH], frame[STRIP_Y0:STRIP_Y1])


def render_westbound_frame(t: float, assets: Dict[str, Any], beat: float, sing_open: float) -> np.ndarray:
    director: WestboundSceneDirector = assets["director"]
    frame = assets["sky_base"].copy()

    # 1. Golden Shore Dawn Glow (Stage 5) + Thunder Sky Flash
    st_a, st_b, mix_b = director.stage_blend(t)
    shore_mix = mix_b if st_b == 5 else (1.0 if st_a == 5 else 0.0)
    if shore_mix > 0.02:
        cv2.addWeighted(frame, 1.0, assets["shore_glow"], 0.65 * shore_mix, 0.0, dst=frame)

    thunder = director.thunder_flash(t)
    if thunder > 0.05:
        flash_val = int(round(38.0 * thunder))
        cv2.add(frame[:STRIP_Y1], (flash_val + 14, flash_val + 8, flash_val), dst=frame[:STRIP_Y1])

    # 2. Twinkling stars & Shooting stars ("like a shooting star")
    for sx, sy, sr, ph in assets["twinkle_stars"]:
        tw = 0.5 + 0.5 * math.sin(t * 4.5 + ph)
        if tw > 0.72:
            v = int(190 + 65 * tw)
            cv2.circle(frame, (sx, sy), sr, (v, v, v - 12), -1, cv2.LINE_AA)

    for prog, sx0, sy0 in director.shooting_stars(t):
        hd_x = sx0 - 340.0 * prog
        hd_y = sy0 + 135.0 * prog
        tl_x = hd_x + 78.0
        tl_y = hd_y - 31.0
        op = math.sin(math.pi * prog)
        col = (int(220 * op), int(242 * op), int(255 * op))
        cv2.line(frame, (int(hd_x), int(hd_y)), (int(tl_x), int(tl_y)), col, 2, cv2.LINE_AA)
        cv2.circle(frame, (int(hd_x), int(hd_y)), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # 3. Drifting night clouds (below top lyric zone)
    cloud_wrap = WIDTH + 320.0
    for c in assets["clouds"]:
        cx = ((c["x0"] + c["spd"] * t) % cloud_wrap) - 160.0
        cy = c["y0"] + 4.0 * math.sin(t * 0.7 + c["phase"])
        sb, sa = assets["cloud_sprites"][c["sprite"]]
        blend_sprite(frame, sb, sa, cx, cy, alpha_mul=0.55)

    # 4. Dual-Layer Seamless Parallax Biomes (scrolling rightward as train rolls West)
    # Train faces left -> world scrolls right -> slice offset decreases as t increases
    far_off = int(round(-t * 62.0)) % TILE_W
    mid_off = int(round(-t * 148.0)) % TILE_W
    biomes = assets["biomes"]

    if mix_b <= 0.005 or st_a == st_b:
        (fb, fm), (mb, mm) = biomes[st_a]
        _blit_biome_layer(frame, fb, fm, far_off)
        _blit_biome_layer(frame, mb, mm, mid_off)
    else:
        buf_a = frame[STRIP_Y0:STRIP_Y1].copy()
        buf_b = frame[STRIP_Y0:STRIP_Y1].copy()
        (fba, fma), (mba, mma) = biomes[st_a]
        (fbb, fmb), (mbb, mmb) = biomes[st_b]
        cv2.copyTo(fba[:, far_off:far_off + WIDTH], fma[:, far_off:far_off + WIDTH], buf_a)
        cv2.copyTo(mba[:, mid_off:mid_off + WIDTH], mma[:, mid_off:mid_off + WIDTH], buf_a)
        cv2.copyTo(fbb[:, far_off:far_off + WIDTH], fmb[:, far_off:far_off + WIDTH], buf_b)
        cv2.copyTo(mbb[:, mid_off:mid_off + WIDTH], mmb[:, mid_off:mid_off + WIDTH], buf_b)
        frame[STRIP_Y0:STRIP_Y1] = cv2.addWeighted(buf_a, 1.0 - mix_b, buf_b, mix_b, 0.0)

    # Stage 3: Silver Mist drifting banks across the Rockies
    rockies_mix = mix_b if st_b == 3 else ((1.0 - mix_b) if st_a == 3 and mix_b > 0 else (1.0 if st_a == 3 else 0.0))
    if rockies_mix > 0.04:
        mist_band = np.zeros((110, WIDTH, 3), dtype=np.uint8)
        mist_y = 435
        for k in range(5):
            mx = int((k * 310 - t * 95.0) % (WIDTH + 280)) - 140
            cv2.ellipse(mist_band, (mx, 55), (175, 28), 0, 0, 360, (195, 185, 175), -1, cv2.LINE_AA)
        mist_band = cv2.GaussianBlur(mist_band, (31, 19), 9.0)
        cv2.addWeighted(frame[mist_y:mist_y + 110], 1.0, mist_band, 0.28 * rockies_mix, 0.0, dst=frame[mist_y:mist_y + 110])

    # Stage 4: Mojave "Ghosts of the Highway" translucent car headlights & taillight streaks
    mojave_mix = mix_b if st_b == 4 else ((1.0 - mix_b) if st_a == 4 and mix_b > 0 else (1.0 if st_a == 4 else 0.0))
    if mojave_mix > 0.04:
        hw_y = STRIP_Y0 + 314
        ghost_layer = np.zeros((54, WIDTH, 3), dtype=np.uint8)
        for idx, (spd, ph) in enumerate([(190.0, 0.1), (-230.0, 0.55), (165.0, 0.82)]):
            gx = int((t * spd + ph * WIDTH) % (WIDTH + 200)) - 100
            if spd > 0:
                cv2.ellipse(ghost_layer, (gx + 22, 27), (28, 7), 0, 0, 360, (175, 225, 255), -1, cv2.LINE_AA)
                cv2.circle(ghost_layer, (gx, 27), 3, (220, 248, 255), -1, cv2.LINE_AA)
            else:
                cv2.ellipse(ghost_layer, (gx - 22, 27), (26, 5), 0, 0, 360, (45, 55, 215), -1, cv2.LINE_AA)
                cv2.circle(ghost_layer, (gx, 27), 3, (85, 95, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(frame[hw_y - 27:hw_y + 27], 1.0, ghost_layer, 0.65 * mojave_mix, 0.0, dst=frame[hw_y - 27:hw_y + 27])

    # 5. Telegraph poles & sagging catenary wires (scrolling right at track speed)
    pole_step = 420
    pole_scroll = (t * 255.0) % pole_step
    pole_xs = [int(round(pole_scroll + k * pole_step - pole_step)) for k in range(5)]
    for i, px in enumerate(pole_xs):
        if -40 <= px <= WIDTH + 40:
            cv2.line(frame, (px, 270), (px, RAIL_Y), (24, 24, 30), 4)
            cv2.line(frame, (px - 14, 282), (px + 14, 282), (24, 24, 30), 3)
            cv2.line(frame, (px - 11, 294), (px + 11, 294), (24, 24, 30), 2)
        if i + 1 < len(pole_xs):
            nx = pole_xs[i + 1]
            mid_x = (px + nx) // 2
            pts = np.array([[px, 282], [mid_x, 302], [nx, 282]], dtype=np.int32)
            cv2.polylines(frame, [pts], False, (36, 36, 44), 1, cv2.LINE_AA)

    # Scrolling Mile Markers ("Every mile marker feels like a gift!")
    mm_step = 960
    mm_x = int(round((t * 320.0 + 380.0) % (WIDTH + mm_step))) - 120
    if -40 <= mm_x <= WIDTH + 40:
        cv2.line(frame, (mm_x, RAIL_Y - 56), (mm_x, RAIL_Y), (36, 38, 44), 4)
        cv2.rectangle(frame, (mm_x - 16, RAIL_Y - 56), (mm_x + 16, RAIL_Y - 36), (222, 226, 232), -1)
        cv2.rectangle(frame, (mm_x - 16, RAIL_Y - 56), (mm_x + 16, RAIL_Y - 36), (34, 36, 42), 2)
        cv2.putText(frame, "W9", (mm_x - 12, RAIL_Y - 41), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (24, 24, 30), 1, cv2.LINE_AA)

    # 6. Railroad Trackbed: Wooden ties + Moonlit Steel Rails
    tie_step = 34
    tie_off = int(round((t * 460.0) % tie_step))
    for tx in range(tie_off - tie_step, WIDTH + tie_step, tie_step):
        pts = np.array([[tx, RAIL_Y + 3], [tx + 14, RAIL_Y + 3], [tx + 22, RAIL_Y + 14], [tx + 6, RAIL_Y + 14]], dtype=np.int32)
        cv2.fillPoly(frame, [pts], (38, 34, 36))
    cv2.line(frame, (0, RAIL_Y), (WIDTH, RAIL_Y), (112, 122, 134), 4)
    cv2.line(frame, (0, RAIL_Y - 1), (WIDTH, RAIL_Y - 1), (218, 228, 240), 1)
    cv2.line(frame, (0, RAIL_Y + 4), (WIDTH, RAIL_Y + 4), (48, 52, 60), 2)

    # 7. Headlight Beam & Firebox Underglow (under/ahead of Locomotive #9)
    flicker = 0.88 + 0.12 * math.sin(t * 23.0) + 0.10 * beat
    cone_roi = frame[340:660, 0:220]
    cv2.add(cone_roi, (assets["headlight_cone"].astype(np.float32) * min(1.15, flicker)).astype(np.uint8), dst=cone_roi)

    fb_intensity = 0.72 + 0.28 * abs(math.sin(t * 17.0)) + 0.30 * director.spark_boost(t) + 0.20 * beat
    fb_roi = frame[560:660, 445:605]
    cv2.add(fb_roi, (assets["firebox_glow"].astype(np.float32) * min(1.3, fb_intensity)).astype(np.uint8), dst=fb_roi)

    # 8. Locomotive #9 + Tender + Coach Chassis with subtle suspension chug bounce
    bob_y = int(round(1.5 * math.sin(t * 26.0) + 1.5 * beat))
    cy1, cy2, cx1, cx2 = assets["chassis_bbox"]
    dst_y1, dst_y2 = cy1 + bob_y, cy2 + bob_y
    cv2.copyTo(assets["chassis_bgr"], assets["chassis_alpha"], frame[dst_y1:dst_y2, cx1:cx2])

    # 9. Animated Wheels & Exact Rigid Connecting/Coupling Rods
    track_v = 460.0
    drv_r = 35
    drv_ang = -(track_v / drv_r) * t
    pil_ang = -(track_v / 17.0) * t
    trl_ang = -(track_v / 22.0) * t
    bog_ang = -(track_v / 16.0) * t

    # Pilot truck (4-6-2 front wheels), Trailing wheel, Tender & Coach bogies
    for px in (258, 298):
        draw_spoked_wheel(frame, px, RAIL_Y - 17, 17, pil_ang, rim_col=(72, 76, 86))
    draw_spoked_wheel(frame, 586, RAIL_Y - 22, 22, trl_ang, rim_col=(52, 54, 128))
    for bx in (686, 724, 768, 804, 886, 924, 1020, 1058, 1188, 1222):
        draw_spoked_wheel(frame, bx, RAIL_Y - 16, 16, bog_ang, rim_col=(62, 66, 78))

    # 3 Big Counterweighted Drive Wheels
    drv_xs = (356, 434, 512)
    drv_cy = RAIL_Y - drv_r
    for dx in drv_xs:
        draw_spoked_wheel(frame, dx, drv_cy, drv_r, drv_ang, has_counterweight=True)

    # Rigid Coupling Rod & Main Piston/Crosshead Linkage
    cr = 18.0
    pin_dx = cr * math.cos(drv_ang)
    pin_dy = cr * math.sin(drv_ang)
    pins = [(dx + pin_dx, drv_cy + pin_dy) for dx in drv_xs]

    # Side coupling rod connecting all 3 drive pins
    cv2.line(frame, (int(round(pins[0][0])), int(round(pins[0][1]))),
             (int(round(pins[2][0])), int(round(pins[2][1]))), (178, 184, 196), 7, cv2.LINE_AA)
    cv2.line(frame, (int(round(pins[0][0])), int(round(pins[0][1]))),
             (int(round(pins[2][0])), int(round(pins[2][1]))), (225, 232, 242), 2, cv2.LINE_AA)

    # Steam cylinder + rigid main rod to center driver pin (pins[1])
    rod_len = 126.0
    disc_arg = max(0.0, rod_len * rod_len - pin_dy * pin_dy)
    x_cross = pins[1][0] - math.sqrt(disc_arg)
    y_cross = float(drv_cy)

    # Slidebars & Steam Cylinder (x=242..282)
    cv2.line(frame, (280, drv_cy - 6), (334, drv_cy - 6), (118, 124, 134), 2)
    cv2.line(frame, (280, drv_cy + 6), (334, drv_cy + 6), (118, 124, 134), 2)
    cv2.line(frame, (280, drv_cy), (int(round(x_cross)), int(round(y_cross))), (196, 202, 212), 4, cv2.LINE_AA)
    cv2.rectangle(frame, (242, drv_cy - 18), (282, drv_cy + 16), (48, 48, 56), -1)
    cv2.rectangle(frame, (242, drv_cy - 18), (282, drv_cy + 16), (68, 182, 232), 2)
    cv2.rectangle(frame, (int(round(x_cross)) - 7, drv_cy - 7), (int(round(x_cross)) + 7, drv_cy + 7), (152, 158, 168), -1)

    cv2.line(frame, (int(round(x_cross)), int(round(y_cross))),
             (int(round(pins[1][0])), int(round(pins[1][1]))), (195, 202, 214), 6, cv2.LINE_AA)
    for px, py in pins:
        cv2.circle(frame, (int(round(px)), int(round(py))), 5, (72, 198, 248), -1, cv2.LINE_AA)

    # 10. Animated Singing Cowboy Troubadour + Swinging Veranda Lantern
    draw_cowboy_troubadour(frame, 1152, 558 + bob_y, t, beat=beat, sing_open=sing_open)
    lan_ang = 0.24 * math.sin(t * 3.6)
    lan_top = (1152, 412 + bob_y)
    lan_bot = (int(round(lan_top[0] + 22 * math.sin(lan_ang))), int(round(lan_top[1] + 22 * math.cos(lan_ang))))
    cv2.line(frame, lan_top, lan_bot, (58, 174, 224), 2, cv2.LINE_AA)
    cv2.circle(frame, lan_bot, 5, (145, 232, 255), -1, cv2.LINE_AA)
    lg_roi = frame[lan_bot[1] - 65:lan_bot[1] + 65, lan_bot[0] - 65:lan_bot[0] + 65]
    if lg_roi.shape[:2] == (130, 130):
        cv2.add(lg_roi, (assets["lantern_glow"].astype(np.float32) * (0.62 + 0.22 * beat)).astype(np.uint8), dst=lg_roi)

    # Low front observation deck wrought-iron safety rail in front of boots
    cv2.line(frame, (1080, 524 + bob_y), (1232, 524 + bob_y), (68, 182, 232), 3, cv2.LINE_AA)
    for rx in range(1096, 1226, 22):
        cv2.line(frame, (rx, 524 + bob_y), (rx, 556 + bob_y), (46, 52, 64), 2)

    # 11. Smokestack Plume, Cylinder Chuffs, Whistle Steam Blast & Boiler Sparks
    smoke_sprites = assets["smoke_sprites"]
    n_sm = len(smoke_sprites)
    # Smokestack puffing plume (drifting backward/right & slightly up, staying below top lyric band)
    for j in range(16):
        p = (t * 0.65 + j / 16.0) % 1.0
        sx = 268.0 + p * 680.0 + 18.0 * math.sin(p * 6.0 + t * 2.0)
        sy = 334.0 - p * 105.0 - 14.0 * math.sin(p * math.pi)
        s_idx = min(n_sm - 1, int(p * n_sm))
        sb, sa = smoke_sprites[s_idx]
        blend_sprite(frame, sb, sa, sx, sy, alpha_mul=0.45 * math.sin(math.pi * p))

    # Cylinder chuff steam puffs (phase-locked to piston reversal)
    chuff_p = (-drv_ang / (2.0 * math.pi)) % 1.0
    for j in range(4):
        cp = (chuff_p + j * 0.25) % 1.0
        cx = 266.0 + cp * 180.0
        cy = drv_cy + 14.0 - cp * 18.0
        sb, sa = smoke_sprites[min(2, int(cp * 3))]
        blend_sprite(frame, sb, sa, cx, cy, alpha_mul=0.35 * (1.0 - cp))

    # Steam Whistle Blast ("and the whistle blows")
    whistle = director.whistle_boost(t)
    if whistle > 0.04:
        for j in range(7):
            wp = (t * 1.9 + j / 7.0) % 1.0
            wx = 469.0 + wp * 195.0
            wy = 364.0 - wp * 115.0 * whistle
            sb, sa = smoke_sprites[min(n_sm - 1, int(wp * 4))]
            blend_sprite(frame, sb, sa, wx, wy, alpha_mul=0.68 * whistle * math.sin(math.pi * wp))

    # Boiler & Smokestack Sparks ("throwing sparks like a shooting star")
    sp_boost = director.spark_boost(t)
    active_sparks = len(assets["sparks"]) if sp_boost > 0.15 else 18
    for idx in range(active_sparks):
        sp = assets["sparks"][idx]
        p = (t / sp["period"] + sp["phase"]) % 1.0
        if sp["is_firebox"]:
            x0, y0 = 515.0, 578.0
            sx = x0 + sp["vx"] * 0.55 * p
            sy = y0 + 28.0 * p - 24.0 * math.sin(math.pi * p)
        else:
            x0, y0 = 268.0, 336.0
            sx = x0 + sp["vx"] * (1.0 + 0.55 * sp_boost) * p
            sy = y0 + sp["vy0"] * (1.0 + 0.3 * sp_boost) * p + 0.5 * sp["grav"] * (p ** 2)
        if 0 <= sx < WIDTH and 190 <= sy < HEIGHT - 4:
            fade = (1.0 - p) ** 0.7
            col = (int(45 * fade), int(165 * fade), int(255 * fade)) if p > 0.35 else (int(145 * fade), int(235 * fade), int(255 * fade))
            cv2.circle(frame, (int(sx), int(sy)), sp["r"], col, -1, cv2.LINE_AA)

    return frame


# ==============================================================================
# 5. CHOREOGRAPHED WESTERN KINETIC LYRIC OVERLAY + DIRECT FFMPEG RENDERER
# ==============================================================================
@dataclass
class LaidOutLine:
    line_idx: int
    start: float
    end: float
    vis_start: float
    vis_end: float
    is_chorus: bool
    font_name: str
    font_size: int
    rows: List[List[Tuple[Dict[str, Any], int, int, int]]]


CHORUS_SUBSTRINGS = (
    "rolling westbound",
    "silver line",
    "moonlight shining",
    "blues behind",
    "hear that thunder",
    "midnight sky",
    "westbound train",
)

PUNCH_WORDS = {
    "westbound", "rolling", "silver", "line", "moonlight", "shining",
    "thunder", "burning", "midnight", "sky", "train", "fly",
    "guitar", "nine", "steel", "whistle", "iron", "horse",
    "kansas", "sparks", "shooting", "star", "rockies", "mist",
    "mojave", "ghosts", "ocean", "roar", "golden", "shore",
}

FIRE_WORDS = {"boiler's", "boilers", "hot", "sparks", "burning", "fire", "golden", "shore"}
MOON_WORDS = {"moonlight", "silver", "midnight", "thunder", "sky", "stars", "star", "ghosts"}


class WestboundLyricChoreographer:
    """Computes balanced Western multi-row layouts & renders 3D/silver-steel/gold/fire FX."""

    def __init__(self, aligned_result: Dict[str, Any], font_manager: FontManager):
        self.fm = font_manager
        self.glyphs = GlyphRenderer(font_manager)
        self.lines_raw = aligned_result.get("lines", [])
        self.total_dur = max(1.0, float(aligned_result.get("metadata", {}).get("total_duration", 30.0)))
        self.singing_start = float(aligned_result.get("metadata", {}).get("singing_start", 5.0))
        self.laid_out: List[LaidOutLine] = self._layout_all_lines()

    @staticmethod
    def _split_words_smart(words: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        n = len(words)
        for idx, w in enumerate(words[:-1]):
            if w["word"].endswith(",") and (0.28 * n <= (idx + 1) <= 0.72 * n):
                return [words[:idx + 1], words[idx + 1:]]
        mid = (n + 1) // 2
        return [words[:mid], words[mid:]]

    def _layout_all_lines(self) -> List[LaidOutLine]:
        out: List[LaidOutLine] = []
        n = len(self.lines_raw)
        max_row_w = WIDTH - 170

        for idx, line in enumerate(self.lines_raw):
            words = line["words"]
            txt_l = line["text"].lower()
            is_chorus = any(sub in txt_l for sub in CHORUS_SUBSTRINGS)
            font_name = "Alfa Slab One" if is_chorus else "Arvo"
            target_size = 62 if is_chorus else 56
            min_size = 46 if is_chorus else 44

            chosen_size = target_size
            split_rows: List[List[Dict[str, Any]]] = [words]

            # Long comma-separated chorus lines read much grander across 2 centered rows
            prefer_two_rows = is_chorus and ("," in line["text"]) and len(words) >= 6
            if not prefer_two_rows:
                while chosen_size >= min_size:
                    space_w = max(16, int(chosen_size * 0.36))
                    widths = [self.glyphs.measure_text(w["word"], font_name, chosen_size)[0] for w in words]
                    total_w = sum(widths) + space_w * max(0, len(words) - 1)
                    if total_w <= max_row_w:
                        split_rows = [words]
                        break
                    chosen_size -= 4
                else:
                    prefer_two_rows = True

            if prefer_two_rows:
                split_rows = self._split_words_smart(words) if len(words) > 2 else [words]
                chosen_size = 54 if is_chorus else 48
                while chosen_size >= 38:
                    space_w = max(15, int(chosen_size * 0.35))
                    fits = True
                    for rw in split_rows:
                        rw_w = sum(self.glyphs.measure_text(w["word"], font_name, chosen_size)[0] for w in rw) + space_w * max(0, len(rw) - 1)
                        if rw_w > max_row_w:
                            fits = False
                            break
                    if fits:
                        break
                    chosen_size -= 4

            space_w = max(16, int(chosen_size * 0.36))
            rows_positioned: List[List[Tuple[Dict[str, Any], int, int, int]]] = []
            y_start = 74 if len(split_rows) == 2 else 98
            row_step = int(chosen_size * 1.24)

            for r_idx, row_words in enumerate(split_rows):
                w_widths = [self.glyphs.measure_text(w["word"], font_name, chosen_size)[0] for w in row_words]
                row_total = sum(w_widths) + space_w * max(0, len(row_words) - 1)
                cursor_x = (WIDTH - row_total) // 2
                cy = y_start + r_idx * row_step
                row_items = []
                for w_dict, ww in zip(row_words, w_widths):
                    row_items.append((w_dict, cursor_x + ww // 2, cy, ww))
                    cursor_x += ww + space_w
                rows_positioned.append(row_items)

            prev_end = self.lines_raw[idx - 1]["end"] if idx > 0 else 0.0
            next_start = self.lines_raw[idx + 1]["start"] if idx + 1 < n else self.total_dur
            vis_start = max(prev_end + 0.04 if idx > 0 else 0.0, line["start"] - 0.16)
            vis_end = min(next_start - 0.04 if idx + 1 < n else self.total_dur, line["end"] + 0.25)

            out.append(LaidOutLine(
                line_idx=idx,
                start=line["start"],
                end=line["end"],
                vis_start=vis_start,
                vis_end=max(line["end"], vis_end),
                is_chorus=is_chorus,
                font_name=font_name,
                font_size=chosen_size,
                rows=rows_positioned,
            ))
        return out

    def is_singing_intensity(self, t: float, ptr: int) -> float:
        n = len(self.laid_out)
        for idx in range(max(0, ptr - 1), min(n, ptr + 2)):
            ln = self.laid_out[idx]
            if ln.start - 0.05 <= t <= ln.end + 0.05:
                for row in ln.rows:
                    for w, _, _, _ in row:
                        if w["start"] <= t <= w["end"]:
                            p = (t - w["start"]) / max(0.05, w["end"] - w["start"])
                            return 0.45 + 0.55 * abs(math.sin(p * math.pi * 2.0 + 0.4))
        return 0.0

    def render_overlay(self, frame: np.ndarray, t: float, beat: float, line_ptr: int) -> int:
        n = len(self.laid_out)
        while line_ptr < n and self.laid_out[line_ptr].vis_end < t - 0.1:
            line_ptr += 1

        # Grand Western Wood-Type Title Card before vocals start
        if t < max(0.0, self.singing_start - 0.35):
            fade_in = clamp01(t / 1.1)
            fade_out = clamp01((self.singing_start - 0.35 - t) / 0.75)
            op = min(fade_in, fade_out)
            if op > 0.02:
                title_g = self.glyphs.render_glyph(
                    "WESTBOUND TRAIN", font_name="Rye", size=80, fill_style="gold",
                    outline_w=6, outline_color="iron", depth_3d=11, color_3d="copper", t=t
                )
                sub_g = self.glyphs.render_glyph(
                    "NUMBER NINE  •  RIDING THE SILVER LINE", font_name="Arvo", size=34, fill_style="silver_steel",
                    outline_w=4, outline_color="iron", depth_3d=6, color_3d="midnight", t=t
                )
                tx = (WIDTH - title_g.shape[1]) // 2
                ty = 48
                PostFX.glow(frame, title_g[..., 3], tx, ty, color="amber", radius=25)
                blend_bgra(frame, title_g, tx, ty, opacity=op)
                blend_bgra(frame, sub_g, (WIDTH - sub_g.shape[1]) // 2, ty + title_g.shape[0] - 10, opacity=op)
                PostFX.glints(frame, [(tx + 40, ty + 28), (tx + title_g.shape[1] - 40, ty + 32)], t)
            return line_ptr

        active_line: Optional[LaidOutLine] = None
        for idx in range(max(0, line_ptr - 1), min(n, line_ptr + 3)):
            ln = self.laid_out[idx]
            if ln.vis_start <= t <= ln.vis_end:
                active_line = ln
                break

        if active_line is not None:
            in_p = clamp01((t - active_line.vis_start) / 0.16)
            out_p = clamp01((active_line.vis_end - t) / 0.18)
            line_alpha = min(in_p, out_p)
            slide_y = int(round((1.0 - ease_out_back(in_p)) * 16))

            for row in active_line.rows:
                for w_dict, cx, cy, _ in row:
                    ws, we = w_dict["start"], w_dict["end"]
                    w_txt = w_dict["word"]
                    w_clean = re.sub(r"[^a-z']+", "", w_txt.lower())
                    is_punch = w_clean in PUNCH_WORDS
                    is_fire = w_clean in FIRE_WORDS
                    is_moon = w_clean in MOON_WORDS

                    if t < ws:
                        fill_st = "solid"
                        col = "silver" if active_line.is_chorus else "cream"
                        glow_on = False
                        depth = 6 if active_line.is_chorus else 5
                        scale = 1.0
                        chromatic_on = False
                        c3d = "midnight" if active_line.is_chorus else (42, 32, 28)
                    elif ws <= t <= we:
                        wp = (t - ws) / max(0.05, we - ws)
                        scale = (1.11 if active_line.is_chorus else 1.08) + 0.05 * math.sin(min(1.0, wp * 2.2) * math.pi)
                        if is_fire:
                            fill_st, col, glow_col = "fire", "gold", "tangerine"
                        elif is_moon:
                            fill_st, col, glow_col = "electric_moon" if active_line.is_chorus else "silver_steel", "moon_cyan", "moon_cyan"
                        elif active_line.is_chorus:
                            fill_st, col, glow_col = "gold" if is_punch else "silver_steel", "gold", "gold" if is_punch else "moon_cyan"
                        else:
                            fill_st, col, glow_col = "gold" if is_punch else "copper_clay", "gold", "amber"

                        glow_on = True
                        depth = 9 if active_line.is_chorus else 7
                        chromatic_on = ((is_punch and active_line.is_chorus) and wp < 0.42)
                        c3d = "copper" if (is_fire or not is_moon) else "midnight"
                    else:
                        fill_st = "silver_static" if active_line.is_chorus else "solid"
                        col = "gold" if is_punch else "cream"
                        glow_on = False
                        depth = 5
                        scale = 1.0
                        chromatic_on = False
                        c3d = "midnight" if active_line.is_chorus else (42, 32, 28)

                    glyph = self.glyphs.render_glyph(
                        w_txt,
                        font_name=active_line.font_name,
                        size=active_line.font_size,
                        fill_style=fill_st,
                        color=col,
                        outline_w=5,
                        outline_color="iron",
                        depth_3d=depth,
                        color_3d=c3d,
                        t=t,
                        bevel=True,
                    )

                    if chromatic_on:
                        glyph = PostFX.chromatic(glyph, shift=4)

                    if abs(scale - 1.0) > 0.01:
                        gw, gh = int(round(glyph.shape[1] * scale)), int(round(glyph.shape[0] * scale))
                        if gw > 4 and gh > 4:
                            glyph = cv2.resize(glyph, (gw, gh), interpolation=cv2.INTER_LINEAR)

                    gx = cx - glyph.shape[1] // 2
                    gy = cy + slide_y - glyph.shape[0] // 2

                    if glow_on:
                        PostFX.glow(frame, glyph[..., 3], gx, gy, color=glow_col, radius=21)

                    blend_bgra(frame, glyph, gx, gy, opacity=line_alpha)

                    if ws <= t <= we:
                        wp = (t - ws) / max(0.05, we - ws)
                        if active_line.is_chorus and is_punch and wp < 0.55:
                            PostFX.shockwave(
                                frame, cx, cy + slide_y, wp / 0.55,
                                max_r=175, color="amber" if is_fire else "moon_cyan"
                            )
                        if active_line.is_chorus or beat > 0.62:
                            PostFX.glints(frame, [(cx - glyph.shape[1] // 3, cy - 16), (cx + glyph.shape[1] // 3, cy + 12)], t)

        return line_ptr


def render_music_video(
    aligned_result: Dict[str, Any],
    audio_path: str,
    out_mp4: str,
    show_hud: bool = False,
    offline_fonts: bool = False,
):
    fm = FontManager(FONTS_CACHE_DIR, allow_download=not offline_fonts)
    fm.prefetch_pack(["Rye", "Alfa Slab One", "Arvo"])

    print("[*] Building 6-biome parallax scenery, Locomotive #9 & troubadour assets...")
    scene_assets = build_scene_assets(aligned_result, fm)
    print("[*] Extracting audio bass envelope for beat-reactive FX...")
    audio_env = AudioEnvelope(audio_path, fps=FPS)
    print("[*] Laying out Western lyric cues & warming font metrics...")
    choreo = WestboundLyricChoreographer(aligned_result, fm)

    total_dur = max(1.0, float(aligned_result["metadata"]["total_duration"]))
    total_frames = max(1, int(math.ceil(total_dur * FPS)))

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", f"{FPS}",
        "-i", "pipe:0",
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "19",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        out_mp4,
    ]

    print(f"[*] Rendering {total_frames} frames ({total_dur:.2f}s @ {FPS:.0f}fps, 1280x720) -> {out_mp4}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    line_ptr = 0
    smooth_sing = 0.0

    try:
        for f_idx in range(total_frames):
            t = f_idx / FPS
            beat = audio_env.pulse(t)
            target_sing = choreo.is_singing_intensity(t, line_ptr)
            smooth_sing = smooth_sing * 0.55 + target_sing * 0.45

            frame = render_westbound_frame(t, scene_assets, beat=beat, sing_open=smooth_sing)
            line_ptr = choreo.render_overlay(frame, t, beat=beat, line_ptr=line_ptr)

            if show_hud:
                mm, ss = int(t // 60), t % 60
                st_a, st_b, mb = scene_assets["director"].stage_blend(t)
                cv2.putText(
                    frame, f"{mm:02d}:{ss:05.2f} | beat={beat:.2f} | stage={st_a}->{st_b} ({mb:.2f})",
                    (20, HEIGHT - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 255), 1, cv2.LINE_AA
                )

            try:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            except BrokenPipeError:
                break

            if (f_idx + 1) % 300 == 0 or f_idx == total_frames - 1:
                el = time.time() - t0
                fps_done = (f_idx + 1) / max(0.01, el)
                eta = (total_frames - f_idx - 1) / max(0.1, fps_done)
                print(f"  Frame {f_idx + 1}/{total_frames} ({100.0 * (f_idx + 1) / total_frames:5.1f}%) | "
                      f"{fps_done:4.1f} fps | ETA {eta:5.1f}s")

        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        err_bytes = proc.stderr.read()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encode failed: {err_bytes.decode('utf-8', errors='replace')}")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()

    print(f"[+] Full Westbound Train music video exported in {time.time() - t0:.2f}s -> {out_mp4}")


# ==============================================================================
# 6. CLI ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="End-to-end Westbound Train ('Number Nine') AI-Aligned Music Video Maker")
    parser.add_argument("--audio", default="song.mp3", help="Input audio file (default: song.mp3)")
    parser.add_argument("--lyrics", default=None, help="Optional lyrics .txt override (defaults to hardcoded Westbound Train lyrics)")
    parser.add_argument("--out", default="westbound_train_music_video.mp4", help="Output MP4 filename")
    parser.add_argument("--aligned-json", default=None, help="Path to save/load aligned JSON")
    parser.add_argument("--force-align", action="store_true", help="Re-run Demucs + CTC alignment even if JSON exists")
    parser.add_argument("--force-stem", action="store_true", help="Re-run Demucs even if cached vocal stem exists")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs model (htdemucs or htdemucs_ft)")
    parser.add_argument("--offline-fonts", action="store_true", help="Skip Google Fonts download and use local/system fonts")
    parser.add_argument("--hud", action="store_true", help="Show subtle timestamp/stage debug HUD at bottom-left")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        raise FileNotFoundError(
            f"Could not find '{args.audio}' in {BASE_DIR}. Please run this script in the folder containing song.mp3 or pass --audio."
        )

    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics_text = f.read()
    else:
        lyrics_text = DEFAULT_WESTBOUND_LYRICS

    stem_base = os.path.splitext(os.path.basename(args.audio))[0]
    out_json = args.aligned_json or f"{stem_base}_aligned.json"
    out_lrc = f"{stem_base}_aligned.lrc"

    if not args.force_align and os.path.exists(out_json) and os.path.getsize(out_json) > 500:
        print(f"[+] Loading existing alignment JSON: {out_json} (use --force-align to recompute)")
        with open(out_json, "r", encoding="utf-8") as f:
            aligned_result = json.load(f)
    else:
        aligned_result = align_song_neural(
            audio_path=args.audio,
            lyrics_text=lyrics_text,
            demucs_model=args.demucs_model,
            force_stem=args.force_stem,
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(aligned_result, f, indent=2)
        with open(out_lrc, "w", encoding="utf-8") as f:
            f.write(export_lrc(aligned_result))
        print(f"[+] Saved alignment JSON -> {out_json} & LRC -> {out_lrc}")

    render_music_video(
        aligned_result=aligned_result,
        audio_path=args.audio,
        out_mp4=args.out,
        show_hud=args.hud,
        offline_fonts=args.offline_fonts,
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "darwin":
        os._exit(0)

