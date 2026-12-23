#!/usr/bin/env python3
"""
rick_astley_music_video.py
==========================
Self-contained end-to-end Rick Astley Music Video Generator:
  1. Separates vocals with Demucs & runs 20ms CTC forced alignment (MMS-300M)
     on rick_astley.mp3 + hardcoded lyrics (cached in ./models_cache, ./stems_cache,
     and rick_astley_aligned.json).
  2. Renders a seamless forever-looping 1280x720 golden-hour London rooftop concert
     with Rick Astley center-stage (trench coat, ginger pompadour, signature dance,
     lyric-synced singing), 80s synth rig + beat-reactive LEDs, and 80s backup dancers.
  3. Composites solid, vivid 3D/chrome/gold/rainbow karaoke lyrics & PostFX synced to
     the exact aligned word timestamps and bass beat, muxed straight with rick_astley.mp3.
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
# HARDCODED RICK ASTLEY LYRICS & VIDEO CONSTANTS
# ==============================================================================
DEFAULT_RICK_LYRICS = """We're no strangers to love
You know the rules and so do I
A full commitment's what I'm thinking of
You wouldn't get this from any other guy
I just wanna tell you how I'm feeling
Gotta make you understand
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
We've known each other for so long
Your heart's been aching, but you're too shy to say it
Inside, we both know what's been going on
We know the game and we're gonna play it
And if you ask me how I'm feeling
Don't tell me you're too blind to see
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Ooh give you up
Ooh give you up
Never gonna give, never gonna give, (give you up)
Never gonna give, never gonna give, (give you up)
We've known each other for so long
Your heart's been aching, but you're too shy to say it
Inside, we both know what's been going on
We know the game and we're gonna play it
I just wanna tell you how I'm feeling
Gotta make you understand
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you
Never gonna give you up
Never gonna let you down
Never gonna run around and desert you
Never gonna make you cry
Never gonna say goodbye
Never gonna tell a lie and hurt you"""

WIDTH = 1280
HEIGHT = 720
FPS = 30.0
LOOP_DURATION_SEC = 30.0


# ==============================================================================
# 1. AUDIO DECODING & CACHED DEMUCS + CTC NEURAL FORCED ALIGNMENT
# ==============================================================================
def decode_audio_ffmpeg(audio_path: str, sr: int = 44100, channels: int = 2) -> np.ndarray:
    if not os.path.exists(audio_path):
        raise FileNotFoundError(
            f"Audio file not found: '{audio_path}'. Place rick_astley.mp3 in the current folder or pass --audio."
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
# 2. KINETIC LYRIC FX ENGINE (BGR-NATIVE, INT32 SAFE BLENDING, GOOGLE FONTS)
# ==============================================================================
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ease_out_back(t: float, s: float = 1.70158) -> float:
    t = clamp01(t) - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - clamp01(t)) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def parse_color_bgr(c: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if isinstance(c, (tuple, list)) and len(c) >= 3:
        return int(c[0]), int(c[1]), int(c[2])
    if isinstance(c, str):
        c = c.strip().lower()
        palette_bgr = {
            "white": (255, 255, 255),
            "black": (14, 12, 16),
            "hot_pink": (145, 35, 255),
            "cyber_cyan": (255, 240, 0),
            "acid_lime": (30, 255, 150),
            "gold": (35, 210, 255),
            "crimson": (65, 25, 245),
            "violet": (255, 55, 185),
            "tangerine": (20, 115, 255),
            "ice_blue": (255, 220, 140),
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

    # int32 prevents 256 * 256 = 65536 uint16 wraparound to 0!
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
    """Fetches Google Fonts .ttf once per family (fast timeout) and caches failures so it never stalls."""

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
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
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
        url = f"https://fonts.googleapis.com/css?family={encoded}:700,400"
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
            print(f"[Fonts] Skipping '{family}' download ({exc}); using fallback font.")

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
            print(f"[Fonts] Checking/fetching {len(missing)} Google Fonts (2.5s timeout)...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                list(ex.map(self.fetch, missing))

    def get_font_path(self, font_name: str = "Bebas Neue") -> str:
        slug = re.sub(r"[^a-z0-9]", "", (font_name or "Bebas Neue").lower())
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
    """Vectorized BGR procedural shaders for glyph interiors."""

    @staticmethod
    def render_bgr(style: str, h: int, w: int, t: float = 0.0, color: Any = "white") -> np.ndarray:
        style = (style or "solid").lower()
        base_bgr = parse_color_bgr(color)
        if style == "solid":
            out = np.empty((h, w, 3), dtype=np.uint8)
            out[...] = base_bgr
            return out

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = yy / max(1.0, float(h - 1))
        nx = xx / max(1.0, float(w - 1))

        if style == "chrome":
            horizon = 0.52 + 0.03 * np.sin(nx * 6.0 + t * 2.2)
            above = ny < horizon
            bgr = np.zeros((h, w, 3), dtype=np.float32)
            t_sky = np.clip(ny / np.maximum(0.01, horizon), 0, 1)
            bgr[above] = np.stack([
                np.full_like(t_sky[above], 255.0),
                175.0 + 80.0 * t_sky[above],
                70.0 + 185.0 * t_sky[above],
            ], axis=-1)
            t_gnd = np.clip((ny - horizon) / np.maximum(0.01, 1.0 - horizon), 0, 1)
            bgr[~above] = np.stack([
                65.0 + 185.0 * t_gnd[~above],
                18.0 + 140.0 * t_gnd[~above],
                35.0 + 195.0 * t_gnd[~above],
            ], axis=-1)
            glare = np.exp(-((ny - horizon) ** 2) / 0.0015) * 200.0
            sweep = np.exp(-((nx * 0.7 + ny * 0.4 - ((t * 0.65) % 1.3)) ** 2) / 0.007) * 150.0
            return np.clip(bgr + (glare + sweep)[..., None], 0, 255).astype(np.uint8)

        if style == "gold":
            horizon = 0.50
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([40.0 + 150.0 * ny, 180.0 + 75.0 * ny, np.full_like(ny, 255.0)], axis=-1),
                np.stack([20.0 + 40.0 * ny, 110.0 + 100.0 * ny, 220.0 - 40.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0018) * 180.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "rainbow":
            hue = (nx * 1.2 + ny * 0.4 - t * 0.6) % 1.0
            r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0.0, 1.0)
            g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0.0, 1.0)
            b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0.0, 1.0)
            return (np.stack([b, g, r], axis=-1) * 255.0).astype(np.uint8)

        if style == "fire":
            v = (np.sin(xx * 0.05 + t * 3.0) + np.sin(yy * 0.06 + t * 5.0) + np.sin((xx + yy) * 0.04 + t * 4.0)) / 3.0
            heat = np.clip(0.55 + 0.45 * v + (ny - 0.45) * 0.8, 0.0, 1.0)
            return np.stack([
                np.clip((heat - 0.7) * 3.5, 0, 1) * 255,
                np.clip((heat - 0.3) * 2.4, 0, 1) * 255,
                np.clip(heat * 3.0, 0, 1) * 255,
            ], axis=-1).astype(np.uint8)

        out = np.empty((h, w, 3), dtype=np.uint8)
        out[...] = base_bgr
        return out


class GlyphRenderer:
    """Renders text into BGRA sprites with cached masks, outlines, bevels & 3D extrusions."""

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
        line_boxes = [d.textbbox((0, 0), ln, font=font) for ln in lines]
        max_w = max(b[2] - b[0] for b in line_boxes) if line_boxes else 20
        ascent, descent = font.getmetrics()
        line_h = ascent + descent + int(size * 0.25)
        pad = int(size * 0.45) + 14

        w, h = max_w + pad * 2, line_h * len(lines) + pad * 2
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        cy = pad
        for ln in lines:
            b = draw.textbbox((0, 0), ln, font=font)
            cx = pad + (max_w - (b[2] - b[0])) // 2 - b[0]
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
        pad = max(outline_w + depth_3d + 8, 12)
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
        font_name: str = "Bebas Neue",
        size: int = 72,
        fill_style: str = "solid",
        color: Any = "white",
        outline_w: int = 5,
        outline_color: Any = "black",
        depth_3d: int = 0,
        color_3d: Any = "hot_pink",
        t: float = 0.0,
        bevel: bool = True,
    ) -> np.ndarray:
        is_static = (fill_style in ("solid", "gold"))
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
    """Fast BGR post-effects: chromatic split, neon glow, shockwaves, glints."""

    @staticmethod
    def chromatic(bgra: np.ndarray, shift: int = 5) -> np.ndarray:
        if shift <= 0 or bgra.shape[1] < 16:
            return bgra
        out = bgra.copy()
        s = min(bgra.shape[1] // 6, shift)
        out[:, s:, 0] = np.maximum(out[:, s:, 0], bgra[:, :-s, 0])
        out[:, :-s, 2] = np.maximum(out[:, :-s, 2], bgra[:, s:, 2])
        return out

    @staticmethod
    def glow(bg: np.ndarray, alpha_mask: np.ndarray, x: int, y: int, color: Any = "cyber_cyan", radius: int = 23) -> np.ndarray:
        col = np.array(parse_color_bgr(color), dtype=np.float32)
        k = radius | 1
        blurred = cv2.GaussianBlur(alpha_mask, (k, k), 0).astype(np.float32) / 255.0
        glow_bgr = np.clip(blurred[..., None] * col, 0, 255).astype(np.uint8)
        return blend_bgra(bg, np.dstack([glow_bgr, (blurred * 200).astype(np.uint8)]), x, y)

    @staticmethod
    def shockwave(bg: np.ndarray, cx: int, cy: int, progress: float, max_r: int = 240, color: Any = "cyber_cyan"):
        if not (0.0 <= progress <= 1.0):
            return
        r = max(2, int(max_r * ease_out_cubic(progress)))
        alpha = (1.0 - progress) ** 1.5
        thick = max(2, int(7 * (1.0 - progress)))
        b, g, red = parse_color_bgr(color)
        col = (int(b * alpha), int(g * alpha), int(red * alpha))
        cv2.circle(bg, (cx, cy), r, col, thick, cv2.LINE_AA)

    @staticmethod
    def glints(bg: np.ndarray, pts: Sequence[Tuple[int, int]], t: float):
        for idx, (px, py) in enumerate(pts):
            pulse = max(0.0, math.sin(t * 9.0 + idx * 1.7)) ** 3
            if pulse < 0.25:
                continue
            sz = int(7 + 13 * pulse)
            c = (int(200 + 55 * pulse), 255, 255)
            cv2.line(bg, (px - sz, py), (px + sz, py), c, 2, cv2.LINE_AA)
            cv2.line(bg, (px, py - sz), (px, py + sz), c, 2, cv2.LINE_AA)
            cv2.circle(bg, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)


class AudioEnvelope:
    """Extracts per-frame normalized bass energy straight via FFmpeg."""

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
            self.energy = np.clip(energy / top, 0.0, 1.0)

    def pulse(self, t: float) -> float:
        idx = min(len(self.energy) - 1, max(0, int(t * self.fps)))
        return float(self.energy[idx])


# ==============================================================================
# 3. SEAMLESS ROOFTOP SCENERY, PROPS & CUSTOM RICK ASTLEY ANIMATION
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


def quad_bezier_pts(p0, p1, p2, steps: int = 8) -> np.ndarray:
    pts = []
    for k in range(steps + 1):
        t = k / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append([int(round(x)), int(round(y))])
    return np.array(pts, dtype=np.int32)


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


def build_static_sky_and_cityscape() -> np.ndarray:
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    sky_h = 472
    top_col = np.array([210.0, 136.0, 56.0], dtype=np.float32)
    mid_col = np.array([235.0, 195.0, 128.0], dtype=np.float32)
    hor_col = np.array([184.0, 224.0, 252.0], dtype=np.float32)

    t_arr = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)[:, None]
    sky_rows = np.zeros((sky_h, 1, 3), dtype=np.float32)
    up_mask = (t_arr < 0.56).flatten()
    t_up = t_arr[up_mask] / 0.56
    t_lo = (t_arr[~up_mask] - 0.56) / 0.44
    sky_rows[up_mask, 0, :] = top_col * (1.0 - t_up) + mid_col * t_up
    sky_rows[~up_mask, 0, :] = mid_col * (1.0 - t_lo) + hor_col * t_lo
    sky_full = np.repeat(sky_rows, WIDTH, axis=1)

    sun_x, sun_y = 215.0, 168.0
    yy, xx = np.mgrid[0:sky_h, 0:WIDTH].astype(np.float32)
    dist = np.sqrt((xx - sun_x) ** 2 + (yy - sun_y) ** 2)
    halo1 = np.exp(-(dist ** 2) / (2.0 * 195.0 ** 2))[:, :, None]
    halo2 = np.exp(-(dist ** 2) / (2.0 * 68.0 ** 2))[:, :, None]
    sun_warm = np.array([175.0, 236.0, 255.0], dtype=np.float32)
    sun_core = np.array([228.0, 250.0, 255.0], dtype=np.float32)
    sky_full = sky_full * (1.0 - 0.45 * halo1) + sun_warm * (0.45 * halo1)
    sky_full = sky_full * (1.0 - 0.68 * halo2) + sun_core * (0.68 * halo2)

    dx, dy = xx - sun_x, yy - sun_y
    angle_field = np.arctan2(dy, dx)
    rays = np.maximum(0.0, np.sin(angle_field * 7.0 + 0.4)) ** 3
    ray_mask = (dist > 25.0) * np.exp(-dist / 420.0) * (dy > -40.0)
    ray_boost = (rays * ray_mask * 0.14)[:, :, None]
    sky_full = sky_full * (1.0 - ray_boost) + sun_core * ray_boost

    canvas[:sky_h] = np.clip(sky_full, 0, 255).astype(np.uint8)
    cv2.circle(canvas, (int(sun_x), int(sun_y)), 28, (220, 248, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(sun_x), int(sun_y)), 19, (242, 253, 255), -1, cv2.LINE_AA)

    far_color = (176, 174, 170)
    far_pts = [
        (0, 470), (0, 396), (62, 396), (62, 378), (110, 378), (110, 405),
        (165, 405), (165, 385), (195, 385),
        (206, 385), (206, 324), (202, 324), (208, 309), (213, 286),
        (218, 309), (224, 324), (220, 324), (220, 385),
        (252, 385), (252, 398), (315, 398), (334, 372), (352, 398), (392, 398),
        (392, 382), (440, 382), (440, 396),
        (465, 396), (465, 366), (475, 355), (492, 355), (502, 366), (502, 396),
        (536, 396), (536, 384), (605, 384), (605, 402), (665, 402), (665, 376),
        (725, 376), (725, 395), (790, 395), (790, 370), (835, 370), (835, 392),
        (900, 392), (918, 366), (936, 392), (985, 392), (985, 374), (1055, 374),
        (1055, 390), (1140, 390), (1140, 368), (1215, 368), (1215, 388),
        (1280, 388), (1280, 470),
    ]
    cv2.fillPoly(canvas, [np.array(far_pts, dtype=np.int32)], far_color, cv2.LINE_AA)
    cv2.ellipse(canvas, (483, 356), (16, 17), 0, 180, 360, far_color, -1, cv2.LINE_AA)
    cv2.line(canvas, (483, 339), (483, 326), far_color, 2, cv2.LINE_AA)

    bg_tree_col = (98, 136, 110)
    for tx, ty, rx, ry in [
        (80, 430, 55, 34), (305, 435, 65, 38), (440, 438, 52, 32),
        (685, 432, 70, 40), (890, 435, 58, 35), (1205, 432, 62, 36),
    ]:
        cv2.ellipse(canvas, (tx, ty), (rx, ry), 0, 0, 360, bg_tree_col, -1, cv2.LINE_AA)

    mid_buildings = [
        (122, 356, 224, 470, (124, 132, 148), (94, 102, 118)),
        (242, 372, 358, 470, (136, 144, 160), (104, 112, 128)),
        (522, 364, 652, 470, (130, 138, 154), (100, 108, 124)),
        (748, 368, 882, 470, (134, 142, 158), (106, 114, 130)),
        (916, 352, 1052, 470, (120, 128, 144), (92, 100, 116)),
        (1062, 338, 1188, 470, (114, 122, 138), (86, 94, 110)),
    ]
    for bx1, by1, bx2, by2, wall_c, roof_c in mid_buildings:
        roof_pts = np.array([[bx1 + 8, by1 - 14], [bx2 - 8, by1 - 14], [bx2 + 3, by1], [bx1 - 3, by1]], dtype=np.int32)
        cv2.fillPoly(canvas, [roof_pts], roof_c, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx1 + 18, by1 - 24), (bx1 + 32, by1 - 12), roof_c, -1)
        cv2.rectangle(canvas, (bx1 + 20, by1 - 29), (bx1 + 24, by1 - 24), (108, 116, 132), -1)
        cv2.rectangle(canvas, (bx1 + 26, by1 - 29), (bx1 + 30, by1 - 24), (108, 116, 132), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), wall_c, -1)
        cv2.rectangle(canvas, (bx1 - 3, by1 - 2), (bx2 + 3, by1 + 4), roof_c, -1)
        for wx in range(bx1 + 14, bx2 - 14, 24):
            for wy in range(by1 + 16, by2 - 20, 30):
                cv2.rectangle(canvas, (wx, wy), (wx + 11, wy + 18), (86, 92, 108), -1)
                cv2.rectangle(canvas, (wx + 2, wy + 2), (wx + 9, wy + 16), (168, 188, 206), -1)
    return canvas


def build_cloud_sprite(w, h, puffs, base_col=(246, 250, 255), shade_col=(208, 215, 232)):
    pad = 20
    cw, ch = w + 2 * pad, h + 2 * pad
    bgr = np.zeros((ch, cw, 3), dtype=np.uint8)
    alpha = np.zeros((ch, cw), dtype=np.float32)
    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad + 6), (rx, ry), 0, 0, 360, shade_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad + 6), (rx, ry), 0, 0, 360, 0.85, -1, cv2.LINE_AA)
    for px, py, rx, ry in puffs:
        cv2.ellipse(bgr, (px + pad, py + pad), (rx, ry), 0, 0, 360, base_col, -1, cv2.LINE_AA)
        cv2.ellipse(alpha, (px + pad, py + pad), (rx, ry), 0, 0, 360, 0.94, -1, cv2.LINE_AA)
    bgr = cv2.GaussianBlur(bgr, (15, 15), 4.5)
    alpha = cv2.GaussianBlur(alpha, (19, 19), 5.5)[:, :, None]
    return bgr, alpha


def build_smoke_sprites(sizes=(26, 34, 44, 56, 70)):
    sprites = []
    for size in sizes:
        bgr = np.full((size, size, 3), 245, dtype=np.uint8)
        alpha = np.zeros((size, size), dtype=np.float32)
        cv2.circle(alpha, (size // 2, size // 2), size // 3, 1.0, -1, cv2.LINE_AA)
        k = max(9, (size // 3) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), size / 9.0)[:, :, None]
        sprites.append((bgr, alpha))
    return sprites


def build_rooftop_stage_layer():
    layer = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    wall_top, wall_bot = 462, 542
    cv2.rectangle(layer, (0, wall_top), (WIDTH, wall_bot), (46, 52, 74), -1)

    rng = np.random.default_rng(1987)
    brick_h, brick_w = 12, 28
    for row, by in enumerate(range(wall_top + 4, wall_bot, brick_h)):
        offset = (brick_w // 2) if (row % 2 == 1) else 0
        for bx in range(-offset, WIDTH, brick_w):
            v = int(rng.integers(-12, 13))
            bc = (max(26, 48 + v), max(30, 56 + v), min(145, 92 + v))
            cv2.rectangle(layer, (bx + 1, by + 1),
                          (bx + brick_w - 2, min(wall_bot - 1, by + brick_h - 2)), bc, -1)
            cv2.line(layer, (bx + 2, by + 1), (bx + brick_w - 3, by + 1),
                     (bc[0] + 8, bc[1] + 9, bc[2] + 12), 1)

    cv2.rectangle(layer, (0, 452), (WIDTH, 465), (164, 174, 186), -1)
    cv2.line(layer, (0, 452), (WIDTH, 452), (206, 215, 226), 2)
    cv2.line(layer, (0, 465), (WIDTH, 465), (96, 102, 112), 2)

    chimney_patches = []
    chimneys = [
        (0, 275, 92, 466, [(26, 248), (64, 248)]),
        (1188, 265, 1280, 466, [(1216, 238), (1254, 238)]),
    ]
    for cx1, cy1, cx2, cy2, pots in chimneys:
        px1, px2 = max(0, cx1 - 8), min(WIDTH, cx2 + 8)
        py1, py2 = 225, 466
        patch = np.zeros((py2 - py1, px2 - px1, 3), dtype=np.uint8)
        pmask = np.zeros((py2 - py1, px2 - px1), dtype=bool)
        lx1, lx2 = cx1 - px1, cx2 - px1
        ly1, ly2 = cy1 - py1, cy2 - py1
        cv2.rectangle(patch, (lx1, ly1), (lx2, ly2), (46, 52, 74), -1)
        pmask[ly1:ly2, lx1:lx2] = True

        for row, by in enumerate(range(ly1 + 6, ly2, 12)):
            off = 12 if (row % 2 == 1) else 0
            for bx in range(lx1 - off, lx2, 26):
                v = int(rng.integers(-11, 12))
                bc = (48 + v, 56 + v, 94 + v)
                xa, xb = max(lx1 + 1, bx + 1), min(lx2 - 1, bx + 24)
                if xb > xa:
                    cv2.rectangle(patch, (xa, by + 1), (xb, min(ly2 - 1, by + 10)), bc, -1)

        cap_x1, cap_x2 = max(0, lx1 - 6), min(px2 - px1, lx2 + 6)
        cv2.rectangle(patch, (cap_x1, ly1 - 10), (cap_x2, ly1 + 4), (164, 174, 186), -1)
        pmask[ly1 - 10:ly1 + 4, cap_x1:cap_x2] = True
        cv2.line(patch, (cap_x1, ly1 - 10), (cap_x2, ly1 - 10), (206, 215, 226), 2)

        for pot_x, pot_y in pots:
            lpx, lpy = pot_x - px1, pot_y - py1
            pts = np.array([[lpx - 10, ly1 - 10], [lpx - 8, lpy], [lpx + 8, lpy], [lpx + 10, ly1 - 10]], dtype=np.int32)
            cv2.fillPoly(patch, [pts], (64, 84, 138), cv2.LINE_AA)
            cv2.rectangle(patch, (lpx - 10, lpy - 5), (lpx + 10, lpy + 2), (72, 94, 152), -1)
            tmp_m = np.zeros_like(pmask, dtype=np.uint8)
            cv2.fillPoly(tmp_m, [pts], 255)
            cv2.rectangle(tmp_m, (lpx - 10, lpy - 5), (lpx + 10, lpy + 2), 255, -1)
            pmask |= (tmp_m > 0)

        chimney_patches.append((py1, py2, px1, px2, patch, pmask))

    deck_top = 540
    plank_ys = [540, 553, 568, 585, 605, 628, 654, 684, 720]
    for idx in range(len(plank_ys) - 1):
        y_a, y_b = plank_ys[idx], plank_ys[idx + 1]
        base = [(58, 68, 84), (64, 75, 92), (54, 63, 78)][idx % 3]
        cv2.rectangle(layer, (0, y_a), (WIDTH, y_b), base, -1)
        cv2.line(layer, (0, y_a), (WIDTH, y_a), (38, 45, 56), 2)
        cv2.line(layer, (0, y_a + 2), (WIDTH, y_a + 2), (78, 90, 108), 1)

    vx, vy = 640.0, 260.0
    for gx in range(-280, WIDTH + 320, 115):
        t_bot = (HEIGHT - vy) / (deck_top - vy)
        bx = vx + (gx - vx) * t_bot
        cv2.line(layer, (int(round(gx)), deck_top), (int(round(bx)), HEIGHT), (40, 48, 60), 2, cv2.LINE_AA)

    for dy in range(12):
        alpha = 0.35 * (1.0 - dy / 12.0)
        row_y = deck_top + dy
        layer[row_y] = np.clip(layer[row_y].astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)

    rug_pts = np.array([[520, 556], [760, 556], [795, 678], [485, 678]], dtype=np.int32)
    cv2.fillPoly(layer, [rug_pts], (42, 34, 128), cv2.LINE_AA)
    inner1 = np.array([[536, 564], [744, 564], [773, 668], [507, 668]], dtype=np.int32)
    cv2.polylines(layer, [inner1], True, (76, 152, 204), 2, cv2.LINE_AA)
    inner2 = np.array([[554, 574], [726, 574], [750, 656], [530, 656]], dtype=np.int32)
    cv2.fillPoly(layer, [inner2], (60, 42, 108), cv2.LINE_AA)
    cv2.polylines(layer, [inner2], True, (112, 182, 224), 1, cv2.LINE_AA)
    for fx in range(490, 795, 8):
        cv2.line(layer, (fx, 678), (fx, 684), (205, 208, 215), 1)

    for pts in [
        [[220, 578], [265, 622], [315, 650], [360, 648]],
        [[460, 588], [485, 648], [550, 675], [610, 672]],
        [[935, 652], [995, 656], [1055, 615], [1065, 582]],
    ]:
        cv2.polylines(layer, [np.array(pts, dtype=np.int32)], False, (22, 22, 26), 3, cv2.LINE_AA)

    for mon_pts, inner_pts in [
        ([[240, 620], [292, 626], [282, 654], [228, 646]], [[244, 625], [285, 630], [278, 648], [235, 642]]),
        ([[982, 622], [1032, 615], [1044, 646], [990, 656]], [[990, 626], [1026, 620], [1034, 640], [995, 647]]),
    ]:
        cv2.fillPoly(layer, [np.array(mon_pts, dtype=np.int32)], (32, 34, 38), cv2.LINE_AA)
        cv2.polylines(layer, [np.array(mon_pts, dtype=np.int32)], True, (68, 72, 78), 2, cv2.LINE_AA)
        cv2.fillPoly(layer, [np.array(inner_pts, dtype=np.int32)], (52, 54, 58), cv2.LINE_AA)

    return layer[452:720].copy(), chimney_patches


def draw_bird(img, cx, cy, scale, wing_angle, tilt=0.0, color=(48, 52, 66)):
    span = 18.0 * scale
    lift = -11.0 * scale * wing_angle
    mid_lift = -7.0 * scale * wing_angle
    l_tip = rot_pt(cx - span, cy + lift, cx, cy, tilt)
    l_mid = rot_pt(cx - span * 0.48, cy + mid_lift - 2.0 * scale, cx, cy, tilt)
    r_tip = rot_pt(cx + span, cy + lift, cx, cy, tilt)
    r_mid = rot_pt(cx + span * 0.48, cy + mid_lift - 2.0 * scale, cx, cy, tilt)
    l_pts = quad_bezier_pts((cx, cy), l_mid, l_tip, steps=6)
    r_pts = quad_bezier_pts((cx, cy), r_mid, r_tip, steps=6)
    thick = max(1, int(round(2.1 * scale)))
    cv2.polylines(img, [l_pts], False, color, thick, cv2.LINE_AA)
    cv2.polylines(img, [r_pts], False, color, thick, cv2.LINE_AA)
    cv2.circle(img, (int(round(cx)), int(round(cy))), max(1, int(round(1.8 * scale))), color, -1, cv2.LINE_AA)


def draw_swaying_tree(img, base_x, base_y, height, width, sway_px, seed=1):
    trunk_top_x = int(round(base_x + sway_px * 0.45))
    trunk_top_y = int(round(base_y - height * 0.62))
    trunk_pts = np.array([
        [base_x - int(width * 0.10), base_y],
        [base_x + int(width * 0.10), base_y],
        [trunk_top_x + int(width * 0.05), trunk_top_y],
        [trunk_top_x - int(width * 0.05), trunk_top_y],
    ], dtype=np.int32)
    cv2.fillPoly(img, [trunk_pts], (42, 56, 78), cv2.LINE_AA)
    cv2.line(img, (trunk_top_x, trunk_top_y + 20),
             (int(round(trunk_top_x - width * 0.25 + sway_px * 0.7)), int(round(base_y - height * 0.72))),
             (42, 56, 78), max(3, int(width * 0.06)), cv2.LINE_AA)
    cv2.line(img, (trunk_top_x, trunk_top_y + 15),
             (int(round(trunk_top_x + width * 0.24 + sway_px * 0.75)), int(round(base_y - height * 0.74))),
             (42, 56, 78), max(3, int(width * 0.06)), cv2.LINE_AA)

    clusters = [
        (-0.28, 0.56, 0.30, 0.23, 0.75), (0.28, 0.58, 0.29, 0.22, 0.75),
        (-0.34, 0.72, 0.26, 0.20, 0.90), (0.32, 0.73, 0.27, 0.21, 0.90),
        (0.0, 0.68, 0.34, 0.25, 0.85), (-0.18, 0.86, 0.25, 0.19, 1.05),
        (0.18, 0.87, 0.24, 0.19, 1.05), (0.0, 0.95, 0.28, 0.20, 1.15),
    ]
    for ox, oy, rx, ry, sw_mul in clusters:
        cx = int(round(base_x + ox * width + sway_px * sw_mul))
        cy = int(round(base_y - oy * height + abs(sway_px) * 0.08))
        cv2.ellipse(img, (cx + 4, cy + 5), (int(width * rx), int(height * ry)),
                    0, 0, 360, (34, 78, 42), -1, cv2.LINE_AA)
    for idx, (ox, oy, rx, ry, sw_mul) in enumerate(clusters):
        cx = int(round(base_x + ox * width + sway_px * sw_mul))
        cy = int(round(base_y - oy * height))
        col = (46, 114, 58) if (idx + seed) % 2 == 0 else (52, 124, 68)
        cv2.ellipse(img, (cx, cy), (int(width * rx * 0.94), int(height * ry * 0.94)),
                    0, 0, 360, col, -1, cv2.LINE_AA)
    for ox, oy, rx, ry, sw_mul in clusters:
        cx = int(round(base_x + ox * width + sway_px * sw_mul - width * 0.05))
        cy = int(round(base_y - oy * height - height * 0.04))
        cv2.ellipse(img, (cx, cy), (int(width * rx * 0.58), int(height * ry * 0.54)),
                    -10, 0, 360, (74, 162, 95), -1, cv2.LINE_AA)


def draw_vox_amp(img, cx, base_y, scale=1.0, pulse=0.5):
    w = int(round(78 * scale))
    h = int(round(62 * scale))
    x1, y1 = cx - w // 2, base_y - h
    x2, y2 = cx + w // 2, base_y
    cv2.ellipse(img, (cx + 4, base_y + 2), (w // 2 + 6, 7), 0, 0, 360, (28, 34, 44), -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 34), -1)

    gx1, gy1 = x1 + 6, y1 + int(14 * scale)
    gx2, gy2 = x2 - 6, y2 - 6
    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (56, 68, 86), -1)
    step = max(6, int(round(8 * scale)))
    for d in range(-h, w + h, step):
        cv2.line(img, (gx1 + d, gy1), (gx1 + d - (gy2 - gy1), gy2), (82, 102, 128), 1, cv2.LINE_AA)
        cv2.line(img, (gx1 + d, gy1), (gx1 + d + (gy2 - gy1), gy2), (82, 102, 128), 1, cv2.LINE_AA)

    cv2.rectangle(img, (x1, y1), (gx1, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (gx2, y1), (x2, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (x1, gy2), (x2, y2), (30, 30, 34), -1)
    cv2.rectangle(img, (x1, y1), (x2, gy1), (36, 36, 42), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (76, 78, 86), 2)

    cv2.line(img, (x1 + 3, gy1), (x2 - 3, gy1), (88, 175, 222), 2)
    cv2.rectangle(img, (cx - 12, gy1 + 4), (cx + 12, gy1 + 12), (96, 178, 225), -1)
    for kx in range(x1 + 12, x2 - 18, 9):
        cv2.circle(img, (kx, y1 + 7), 2, (165, 168, 175), -1, cv2.LINE_AA)
    glow_r = int(round(40 + 40 * pulse))
    cv2.circle(img, (x2 - 10, y1 + 7), 4, (35, 35, 175 + glow_r), -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - 10, y1 + 7), 2, (120, 120, 255), -1, cv2.LINE_AA)


def draw_boom_mic_stand(img, base_x, base_y, joint_y, mic_x, mic_y):
    cv2.ellipse(img, (base_x, base_y + 1), (18, 5), 0, 0, 360, (28, 32, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (base_x, base_y), (16, 4), 0, 0, 360, (68, 72, 80), -1, cv2.LINE_AA)
    cv2.line(img, (base_x, base_y), (base_x, joint_y), (172, 178, 186), 3, cv2.LINE_AA)
    cv2.line(img, (base_x - 1, base_y), (base_x - 1, joint_y), (225, 232, 238), 1, cv2.LINE_AA)
    mid_y = int(lerp(base_y, joint_y, 0.45))
    cv2.line(img, (base_x, mid_y - 6), (base_x, mid_y + 6), (48, 52, 58), 5, cv2.LINE_AA)
    cv2.circle(img, (base_x, joint_y), 4, (45, 48, 55), -1, cv2.LINE_AA)

    dx, dy = mic_x - base_x, mic_y - joint_y
    tail_x, tail_y = int(round(base_x - dx * 0.24)), int(round(joint_y - dy * 0.24))
    cv2.line(img, (tail_x, tail_y), (mic_x, mic_y), (178, 184, 192), 2, cv2.LINE_AA)
    cv2.circle(img, (tail_x, tail_y), 3, (40, 42, 48), -1, cv2.LINE_AA)
    cv2.circle(img, (mic_x, mic_y), 6, (152, 158, 166), -1, cv2.LINE_AA)
    cv2.circle(img, (mic_x - 1, mic_y - 1), 2, (234, 238, 244), -1, cv2.LINE_AA)


def draw_music_note(img, cx, cy, scale, alpha_val, kind=0):
    if alpha_val <= 0.02:
        return
    r = int(round(18 * scale))
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(img.shape[1], cx + r), min(img.shape[0], cy + r)
    if x2 <= x1 or y2 <= y1:
        return
    patch = img[y1:y2, x1:x2].copy()
    lcx, lcy = cx - x1, cy - y1
    col = (242, 248, 255)
    head_r = max(3, int(round(4.5 * scale)))
    stem_h = int(round(14 * scale))

    if kind == 0:
        cv2.ellipse(patch, (lcx - 2, lcy + 4), (head_r, int(head_r * 0.72)), -22, 0, 360, col, -1, cv2.LINE_AA)
        cv2.line(patch, (lcx + head_r - 3, lcy + 3), (lcx + head_r - 3, lcy + 3 - stem_h), col, 2, cv2.LINE_AA)
        flag = np.array([[lcx + head_r - 3, lcy + 3 - stem_h],
                         [lcx + head_r + 4, lcy + 6 - stem_h],
                         [lcx + head_r + 2, lcy + 11 - stem_h]], dtype=np.int32)
        cv2.polylines(patch, [flag], False, col, 2, cv2.LINE_AA)
    else:
        d = int(round(6 * scale))
        cv2.ellipse(patch, (lcx - d, lcy + 5), (head_r, int(head_r * 0.7)), -22, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(patch, (lcx + d - 2, lcy + 3), (head_r, int(head_r * 0.7)), -22, 0, 360, col, -1, cv2.LINE_AA)
        s1_x, s2_x = lcx - d + head_r - 2, lcx + d - 2 + head_r - 2
        cv2.line(patch, (s1_x, lcy + 4), (s1_x, lcy + 4 - stem_h), col, 2, cv2.LINE_AA)
        cv2.line(patch, (s2_x, lcy + 2), (s2_x, lcy + 2 - stem_h), col, 2, cv2.LINE_AA)
        cv2.line(patch, (s1_x, lcy + 4 - stem_h), (s2_x, lcy + 2 - stem_h), col, 3, cv2.LINE_AA)

    img[y1:y2, x1:x2] = cv2.addWeighted(patch, alpha_val, img[y1:y2, x1:x2], 1.0 - alpha_val, 0)


def draw_80s_synth_rig(img, cx: int, base_y: int, u: float, beat: float):
    tau = 2.0 * math.pi
    pulse = 0.4 + 0.6 * max(beat, 0.5 + 0.5 * math.sin(tau * 28 * u))
    cv2.ellipse(img, (cx, base_y + 2), (76, 10), 0, 0, 360, (24, 28, 38), -1, cv2.LINE_AA)

    cv2.line(img, (cx - 46, base_y), (cx + 42, base_y - 78), (165, 172, 182), 4, cv2.LINE_AA)
    cv2.line(img, (cx + 46, base_y), (cx - 42, base_y - 78), (165, 172, 182), 4, cv2.LINE_AA)

    for sy, sw, accent in [(base_y - 82, 118, (195, 55, 255)), (base_y - 58, 130, (255, 210, 45))]:
        x1, x2 = cx - sw // 2, cx + sw // 2
        cv2.rectangle(img, (x1, sy - 14), (x2, sy + 2), (32, 34, 42), -1)
        cv2.rectangle(img, (x1, sy - 14), (x2, sy + 2), (78, 82, 96), 1)
        cv2.line(img, (x1 + 4, sy - 11), (x2 - 4, sy - 11), accent, 2)
        cv2.rectangle(img, (x1 + 8, sy - 5), (x2 - 8, sy + 1), (235, 238, 244), -1)
        for kx in range(x1 + 12, x2 - 12, 7):
            if (kx // 7) % 7 not in (2, 6):
                cv2.line(img, (kx, sy - 5), (kx, sy - 1), (26, 28, 34), 2)

    for bi in range(9):
        bx = cx - 40 + bi * 10
        bh = int(round((5 + 14 * abs(math.sin(tau * 14 * u + bi * 0.7))) * (0.55 + 0.65 * pulse)))
        col = (60, 245, 140) if bi < 5 else ((35, 220, 255) if bi < 7 else (145, 55, 255))
        cv2.rectangle(img, (bx, base_y - 98 - bh), (bx + 6, base_y - 98), col, -1)

    bx, by = cx + 96, base_y
    cv2.rectangle(img, (bx - 24, by - 26), (bx + 24, by), (38, 40, 48), -1)
    cv2.rectangle(img, (bx - 24, by - 26), (bx + 24, by), (110, 116, 128), 1)
    cv2.rectangle(img, (bx - 26, by - 56), (bx + 26, by - 26), (168, 174, 184), -1)
    cv2.rectangle(img, (bx - 26, by - 56), (bx + 26, by - 26), (82, 86, 94), 2)
    cv2.line(img, (bx - 14, by - 62), (bx + 14, by - 62), (195, 200, 210), 3)
    cv2.line(img, (bx - 14, by - 62), (bx - 14, by - 56), (140, 145, 154), 3)
    cv2.line(img, (bx + 14, by - 62), (bx + 14, by - 56), (140, 145, 154), 3)
    sp_r = int(round(9 + 1.5 * pulse))
    for sx in (bx - 15, bx + 15):
        cv2.circle(img, (sx, by - 39), sp_r, (34, 36, 42), -1, cv2.LINE_AA)
        cv2.circle(img, (sx, by - 39), sp_r, (215, 220, 228), 1, cv2.LINE_AA)
    cv2.rectangle(img, (bx - 6, by - 46), (bx + 6, by - 35), (42, 46, 54), -1)


def draw_80s_backup_dancer(img, base_x: int, base_y: int, u: float, style: str = "bartender", phase: float = 0.0):
    tau = 2.0 * math.pi
    sway = 14.0 * math.sin(tau * 14 * u + phase)
    bounce = 6.0 * abs(math.sin(tau * 28 * u + phase))
    lean = 0.09 * math.sin(tau * 14 * u + phase)
    arm_wave = math.sin(tau * 28 * u + phase)

    cv2.ellipse(img, (int(base_x + sway * 0.25), base_y + 3), (28, 7), 0, 0, 360, (26, 32, 42), -1, cv2.LINE_AA)

    hip_x = base_x + sway * 0.7
    hip_y = base_y - 80 + bounce
    l_foot = (base_x - 14 + sway * 0.2, base_y)
    r_foot = (base_x + 14 + sway * 0.2, base_y - 2.0 * max(0.0, math.sin(tau * 28 * u + phase)))

    if style == "bartender":
        pants_col, shirt_col, vest_col = (28, 28, 34), (232, 236, 242), (34, 36, 46)
        skin_col, hair_col = (146, 174, 212), (26, 26, 30)
    else:
        pants_col, shirt_col, vest_col = (44, 40, 56), (205, 195, 65), (135, 45, 210)
        skin_col, hair_col = (176, 198, 232), (42, 62, 108)

    for fx, fy in (l_foot, r_foot):
        kx = (hip_x + fx) * 0.5 + sway * 0.15
        ky = (hip_y + fy) * 0.5 + bounce * 0.3
        cv2.line(img, (int(hip_x + (-8 if fx == l_foot[0] else 8)), int(hip_y)), (int(kx), int(ky)), pants_col, 13, cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(fx), int(fy)), pants_col, 11, cv2.LINE_AA)
        cv2.ellipse(img, (int(fx), int(fy) + 2), (9, 4), 0, 0, 360, (18, 18, 22), -1, cv2.LINE_AA)

    torso = rot_pts([
        (hip_x - 19, hip_y + 8), (hip_x + 19, hip_y + 8),
        (hip_x + 22, hip_y - 52), (hip_x + 9, hip_y - 60),
        (hip_x - 9, hip_y - 60), (hip_x - 22, hip_y - 52),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [torso], shirt_col, cv2.LINE_AA)

    if style == "bartender":
        vest = rot_pts([
            (hip_x - 19, hip_y + 8), (hip_x + 19, hip_y + 8),
            (hip_x + 21, hip_y - 50), (hip_x + 8, hip_y - 58),
            (hip_x, hip_y - 34), (hip_x - 8, hip_y - 58), (hip_x - 21, hip_y - 50),
        ], hip_x, hip_y, lean)
        cv2.fillPoly(img, [vest], vest_col, cv2.LINE_AA)
        bt = rot_pt(hip_x, hip_y - 54, hip_x, hip_y, lean)
        cv2.circle(img, (int(bt[0]), int(bt[1])), 3, (40, 40, 195), -1, cv2.LINE_AA)
    else:
        stripe = rot_pts([
            (hip_x - 20, hip_y - 24), (hip_x + 20, hip_y - 24),
            (hip_x + 21, hip_y - 36), (hip_x - 21, hip_y - 36),
        ], hip_x, hip_y, lean)
        cv2.fillPoly(img, [stripe], vest_col, cv2.LINE_AA)

    sh_l = rot_pt(hip_x - 21, hip_y - 53, hip_x, hip_y, lean)
    sh_r = rot_pt(hip_x + 21, hip_y - 53, hip_x, hip_y, lean)
    l_hand = (sh_l[0] - 12 + 8 * arm_wave, sh_l[1] + 20 - 12 * abs(arm_wave))
    r_hand = (sh_r[0] + 12 + 8 * arm_wave, sh_r[1] + 20 - 12 * abs(arm_wave))
    for sh, hd, side in [(sh_l, l_hand, -1), (sh_r, r_hand, 1)]:
        elb = ((sh[0] + hd[0]) * 0.5 + side * 10, (sh[1] + hd[1]) * 0.5 + 10)
        cv2.line(img, (int(sh[0]), int(sh[1])), (int(elb[0]), int(elb[1])), shirt_col, 10, cv2.LINE_AA)
        cv2.line(img, (int(elb[0]), int(elb[1])), (int(hd[0]), int(hd[1])), shirt_col, 9, cv2.LINE_AA)
        cv2.circle(img, (int(hd[0]), int(hd[1])), 4, skin_col, -1, cv2.LINE_AA)

    neck = rot_pt(hip_x, hip_y - 62, hip_x, hip_y, lean)
    hx, hy = int(round(neck[0] + sway * 0.12)), int(round(neck[1] - 18))
    cv2.line(img, (int(neck[0]), int(neck[1]) + 3), (hx, hy + 10), skin_col, 9, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy), (13, 16), 0, 0, 360, skin_col, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy - 10), (14, 9), 0, 175, 365, hair_col, -1, cv2.LINE_AA)
    if style != "bartender":
        cv2.rectangle(img, (hx - 9, hy - 4), (hx - 1, hy + 1), (24, 24, 30), -1)
        cv2.rectangle(img, (hx + 1, hy - 4), (hx + 9, hy + 1), (24, 24, 30), -1)
        cv2.line(img, (hx - 10, hy - 2), (hx + 10, hy - 2), (24, 24, 30), 1)
    else:
        cv2.circle(img, (hx - 4, hy - 2), 2, (28, 30, 36), -1, cv2.LINE_AA)
        cv2.circle(img, (hx + 4, hy - 2), 2, (28, 30, 36), -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 6), (5, 3), 0, 0, 180, (68, 52, 85), 2, cv2.LINE_AA)


def draw_rick_astley(img, base_x: int, base_y: int, u: float, sing_open: float = 0.0, beat: float = 0.0):
    tau = 2.0 * math.pi
    sway = 18.0 * math.sin(tau * 14 * u)
    bounce = 6.5 * abs(math.sin(tau * 28 * u))
    lean = 0.085 * math.sin(tau * 14 * u)
    head_nod = 0.09 * math.sin(tau * 28 * u + 0.5)
    l_pump = math.sin(tau * 28 * u)
    r_pump = math.sin(tau * 28 * u + math.pi * 0.85)

    cv2.ellipse(img, (int(base_x + sway * 0.25), base_y + 5), (46, 11), 0, 0, 360, (24, 28, 38), -1, cv2.LINE_AA)

    hip_x = base_x + sway * 0.72
    hip_y = base_y - 108 + bounce
    step_l = -4.0 * max(0.0, math.sin(tau * 28 * u))
    step_r = -4.0 * max(0.0, math.sin(tau * 28 * u + math.pi))

    l_foot = (base_x - 20 + sway * 0.15, base_y + step_l)
    r_foot = (base_x + 20 + sway * 0.15, base_y + step_r)
    pants_col = (30, 32, 40)

    for fx, fy, sx_off in [(l_foot[0], l_foot[1], -12), (r_foot[0], r_foot[1], 12)]:
        hx_leg = hip_x + sx_off
        kx = (hx_leg + fx) * 0.5 + sway * 0.15
        ky = (hip_y + fy) * 0.5 + bounce * 0.35
        cv2.line(img, (int(hx_leg), int(hip_y)), (int(kx), int(ky)), pants_col, 17, cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(fx), int(fy)), pants_col, 15, cv2.LINE_AA)
        cv2.ellipse(img, (int(fx) + (4 if sx_off > 0 else -4), int(fy) + 2),
                    (13, 6), 0, 0, 360, (18, 18, 22), -1, cv2.LINE_AA)

    coat_col, coat_hi, coat_dark = (124, 166, 206), (150, 192, 228), (88, 122, 158)
    tail_lag = -8.0 * math.sin(tau * 14 * u - 0.5)

    coat_skirt = rot_pts([
        (hip_x - 27, hip_y - 12), (hip_x + 27, hip_y - 12),
        (hip_x + 42 + tail_lag, hip_y + 62), (hip_x + 12 + tail_lag * 0.7, hip_y + 66),
        (hip_x - 12 + tail_lag * 0.7, hip_y + 66), (hip_x - 42 + tail_lag, hip_y + 62),
    ], hip_x, hip_y, lean * 0.6)
    cv2.fillPoly(img, [coat_skirt], coat_col, cv2.LINE_AA)
    cv2.polylines(img, [coat_skirt], True, coat_dark, 2, cv2.LINE_AA)

    torso_pts = rot_pts([
        (hip_x - 28, hip_y + 6), (hip_x + 28, hip_y + 6),
        (hip_x + 33, hip_y - 68), (hip_x + 14, hip_y - 79),
        (hip_x - 14, hip_y - 79), (hip_x - 33, hip_y - 68),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [torso_pts], coat_col, cv2.LINE_AA)
    cv2.polylines(img, [torso_pts], True, coat_dark, 2, cv2.LINE_AA)

    shirt_pts = rot_pts([
        (hip_x - 14, hip_y - 78), (hip_x + 14, hip_y - 78),
        (hip_x + 7, hip_y - 18), (hip_x - 7, hip_y - 18),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [shirt_pts], (232, 224, 212), cv2.LINE_AA)
    for st_x in (-8, -3, 3, 8):
        p1 = rot_pt(hip_x + st_x, hip_y - 77, hip_x, hip_y, lean)
        p2 = rot_pt(hip_x + st_x * 0.5, hip_y - 22, hip_x, hip_y, lean)
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (195, 160, 115), 1, cv2.LINE_AA)

    lap_l = rot_pts([
        (hip_x - 14, hip_y - 78), (hip_x - 26, hip_y - 60), (hip_x - 14, hip_y - 36), (hip_x - 6, hip_y - 42)
    ], hip_x, hip_y, lean)
    lap_r = rot_pts([
        (hip_x + 14, hip_y - 78), (hip_x + 26, hip_y - 60), (hip_x + 14, hip_y - 36), (hip_x + 6, hip_y - 42)
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [lap_l], coat_hi, cv2.LINE_AA)
    cv2.fillPoly(img, [lap_r], coat_hi, cv2.LINE_AA)
    cv2.polylines(img, [lap_l], True, coat_dark, 1, cv2.LINE_AA)
    cv2.polylines(img, [lap_r], True, coat_dark, 1, cv2.LINE_AA)

    belt = rot_pts([
        (hip_x - 28, hip_y - 12), (hip_x + 28, hip_y - 12),
        (hip_x + 28, hip_y - 4), (hip_x - 28, hip_y - 4),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [belt], coat_dark, cv2.LINE_AA)
    bkl = rot_pt(hip_x, hip_y - 8, hip_x, hip_y, lean)
    cv2.rectangle(img, (int(bkl[0]) - 5, int(bkl[1]) - 4), (int(bkl[0]) + 5, int(bkl[1]) + 4), (45, 52, 62), 2)

    neck_pt = rot_pt(hip_x, hip_y - 80, hip_x, hip_y, lean)
    head_cx = neck_pt[0] + math.sin(head_nod) * 5.0
    head_cy = neck_pt[1] - 24.0
    hx, hy = int(round(head_cx)), int(round(head_cy))

    skin_col = (178, 202, 238)
    hair_base, hair_hi, hair_dark = (48, 96, 178), (74, 136, 218), (36, 72, 138)

    cv2.line(img, (int(neck_pt[0]), int(neck_pt[1]) + 4), (hx, hy + 12), skin_col, 13, cv2.LINE_AA)
    cv2.line(img, (int(neck_pt[0]) - 11, int(neck_pt[1]) - 4), (int(neck_pt[0]) - 2, int(neck_pt[1]) + 5), (235, 238, 244), 4, cv2.LINE_AA)
    cv2.line(img, (int(neck_pt[0]) + 11, int(neck_pt[1]) - 4), (int(neck_pt[0]) + 2, int(neck_pt[1]) + 5), (235, 238, 244), 4, cv2.LINE_AA)

    cv2.ellipse(img, (hx, hy), (17, 21), math.degrees(head_nod * 0.45), 0, 360, skin_col, -1, cv2.LINE_AA)

    cv2.ellipse(img, (hx - 14, hy - 6), (5, 11), 0, 0, 360, hair_dark, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx + 14, hy - 6), (5, 11), 0, 0, 360, hair_dark, -1, cv2.LINE_AA)
    pomp_pts = np.array([
        [hx - 18, hy - 10], [hx - 21, hy - 22], [hx - 10, hy - 33],
        [hx + 6, hy - 35], [hx + 21, hy - 26], [hx + 18, hy - 10],
        [hx + 9, hy - 15], [hx - 5, hy - 14],
    ], dtype=np.int32)
    cv2.fillPoly(img, [pomp_pts], hair_base, cv2.LINE_AA)
    pomp_wave = np.array([
        [hx - 13, hy - 20], [hx - 4, hy - 30], [hx + 12, hy - 28], [hx + 14, hy - 18], [hx + 2, hy - 21]
    ], dtype=np.int32)
    cv2.fillPoly(img, [pomp_wave], hair_hi, cv2.LINE_AA)

    cv2.circle(img, (hx - 6, hy - 3), 2, (34, 38, 46), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 6, hy - 3), 2, (34, 38, 46), -1, cv2.LINE_AA)
    cv2.line(img, (hx - 10, hy - 8), (hx - 3, hy - 7), hair_dark, 2, cv2.LINE_AA)
    cv2.line(img, (hx + 3, hy - 7), (hx + 10, hy - 8), hair_dark, 2, cv2.LINE_AA)
    cv2.line(img, (hx, hy - 1), (hx + 1, hy + 4), (140, 162, 198), 2, cv2.LINE_AA)

    m_open = clamp01(sing_open)
    if m_open > 0.12:
        mh = max(2, int(round(2 + 5.0 * m_open)))
        cv2.ellipse(img, (hx, hy + 10), (5, mh), 0, 0, 360, (44, 34, 86), -1, cv2.LINE_AA)
        cv2.line(img, (hx - 3, hy + 10 - mh + 1), (hx + 3, hy + 10 - mh + 1), (242, 245, 250), 1, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (hx, hy + 9), (5, 2), 0, 0, 180, (82, 58, 92), 2, cv2.LINE_AA)

    sh_l = rot_pt(hip_x - 29, hip_y - 68, hip_x, hip_y, lean)
    sh_r = rot_pt(hip_x + 29, hip_y - 68, hip_x, hip_y, lean)

    l_elbow = (sh_l[0] - 18 + 6 * l_pump, sh_l[1] + 24)
    l_hand = (l_elbow[0] + 20 + 8 * l_pump, l_elbow[1] - 18 - 10 * abs(l_pump))
    r_elbow = (sh_r[0] + 18 + 6 * r_pump, sh_r[1] + 24)
    r_hand = (r_elbow[0] - 16 + 8 * r_pump, r_elbow[1] - 20 - 10 * abs(r_pump))

    for sh, elb, hd in [(sh_l, l_elbow, l_hand), (sh_r, r_elbow, r_hand)]:
        cv2.line(img, (int(sh[0]), int(sh[1])), (int(elb[0]), int(elb[1])), coat_col, 14, cv2.LINE_AA)
        cv2.line(img, (int(elb[0]), int(elb[1])), (int(hd[0]), int(hd[1])), coat_col, 12, cv2.LINE_AA)
        cv2.circle(img, (int(hd[0]), int(hd[1])), 6, skin_col, -1, cv2.LINE_AA)

    return hx, hy + 10


# ==============================================================================
# 4. SCENE ASSETS & KINETIC LYRIC CHOREOGRAPHER
# ==============================================================================
def build_scene_assets():
    sky_city = build_static_sky_and_cityscape()
    deck_and_wall, chimney_patches = build_rooftop_stage_layer()

    cloud_specs = [
        (160, 68, [(40, 42, 30, 20), (74, 32, 36, 26), (112, 42, 30, 20), (84, 46, 46, 18)]),
        (210, 82, [(44, 52, 36, 22), (88, 36, 44, 30), (138, 44, 38, 24), (168, 54, 28, 18), (105, 56, 56, 20)]),
        (135, 56, [(32, 36, 24, 16), (64, 26, 32, 22), (98, 36, 26, 16)]),
    ]
    cloud_sprites = [build_cloud_sprite(w, h, puffs) for w, h, puffs in cloud_specs]
    smoke_sprites = build_smoke_sprites((26, 34, 44, 56, 70))

    clouds = [
        {"x0": 90,   "y0": 195, "laps": 1, "bob": 2, "amp_y": 5, "sprite": 0, "phase": 0.2},
        {"x0": 420,  "y0": 235, "laps": 1, "bob": 3, "amp_y": 4, "sprite": 2, "phase": 1.5},
        {"x0": 750,  "y0": 182, "laps": 1, "bob": 2, "amp_y": 6, "sprite": 1, "phase": 2.8},
        {"x0": 1080, "y0": 212, "laps": 1, "bob": 2, "amp_y": 4, "sprite": 0, "phase": 4.1},
        {"x0": 260,  "y0": 258, "laps": 2, "bob": 3, "amp_y": 5, "sprite": 2, "phase": 0.9},
        {"x0": 940,  "y0": 245, "laps": 2, "bob": 2, "amp_y": 5, "sprite": 1, "phase": 3.3},
    ]

    birds = []
    for k in range(5):
        row_off = abs(k - 2)
        birds.append({
            "x0": 140 - row_off * 24, "y0": 215 + (k - 2) * 14,
            "laps": 2, "amp_y": 7, "bob": 4, "flaps": 42, "glide": 3,
            "scale": 0.72, "phase": k * 0.45, "color": (56, 62, 78),
        })
    for x0, y0, laps, ay, bob, fl, gl, sc, ph, col in [
        (520,  255, 2, 10, 3, 38, 2, 0.95, 1.1, (44, 48, 62)),
        (860,  195, 3, 12, 4, 48, 3, 0.85, 2.4, (48, 52, 68)),
        (1140, 240, 2, 8,  3, 36, 2, 1.05, 0.3, (40, 44, 58)),
        (310,  285, 2, 9,  2, 40, 3, 0.80, 3.8, (54, 58, 74)),
        (1010, 220, 2, 11, 3, 44, 2, 0.92, 4.7, (46, 50, 64)),
    ]:
        birds.append({
            "x0": x0, "y0": y0, "laps": laps, "amp_y": ay, "bob": bob,
            "flaps": fl, "glide": gl, "scale": sc, "phase": ph, "color": col
        })

    rng = np.random.default_rng(19870727)
    motes = [
        {
            "cx": float(rng.integers(80, WIDTH - 80)),
            "cy": float(rng.integers(180, 580)),
            "rx": float(rng.uniform(10, 26)),
            "ry": float(rng.uniform(6, 16)),
            "cycles": int(rng.integers(2, 5)),
            "phase": float(rng.uniform(0, 2 * math.pi)),
            "r": int(rng.integers(1, 3)),
        }
        for _ in range(28)
    ]

    leaves = [
        {"x0": 150, "y0": 285, "laps": 2, "bob": 4, "amp_y": 24, "phase": 0.4, "col": (56, 148, 82)},
        {"x0": 620, "y0": 320, "laps": 2, "bob": 3, "amp_y": 20, "phase": 2.1, "col": (66, 162, 115)},
        {"x0": 980, "y0": 270, "laps": 2, "bob": 5, "amp_y": 22, "phase": 4.2, "col": (52, 138, 168)},
    ]

    notes = [
        {"x": 360, "y": 420, "cycles": 6, "phase": 0.00, "kind": 0, "scale": 1.0},
        {"x": 580, "y": 402, "cycles": 6, "phase": 0.25, "kind": 1, "scale": 1.05},
        {"x": 690, "y": 412, "cycles": 6, "phase": 0.55, "kind": 0, "scale": 0.95},
        {"x": 910, "y": 420, "cycles": 6, "phase": 0.78, "kind": 1, "scale": 1.0},
    ]

    return {
        "sky_city": sky_city,
        "deck_and_wall": deck_and_wall,
        "chimney_patches": chimney_patches,
        "cloud_sprites": cloud_sprites,
        "smoke_sprites": smoke_sprites,
        "clouds": clouds,
        "birds": birds,
        "motes": motes,
        "leaves": leaves,
        "notes": notes,
    }


def render_rick_stage_frame(t: float, assets: Dict[str, Any], beat: float, sing_open: float) -> np.ndarray:
    u = (t % LOOP_DURATION_SEC) / LOOP_DURATION_SEC
    tau = 2.0 * math.pi
    frame = assets["sky_city"].copy()

    cloud_wrap = WIDTH + 320
    for c in assets["clouds"]:
        cx = ((c["x0"] + c["laps"] * cloud_wrap * u) % cloud_wrap) - 160.0
        cy = c["y0"] + c["amp_y"] * math.sin(tau * c["bob"] * u + c["phase"])
        sbgr, sa = assets["cloud_sprites"][c["sprite"]]
        blend_sprite(frame, sbgr, sa, cx, cy)

    bird_wrap = WIDTH + 180
    for b in assets["birds"]:
        bx = ((b["x0"] + b["laps"] * bird_wrap * u) % bird_wrap) - 90.0
        by = b["y0"] + b["amp_y"] * math.sin(tau * b["bob"] * u + b["phase"])
        glide_factor = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(tau * b["glide"] * u + b["phase"]))
        wing_ang = glide_factor * math.sin(tau * b["flaps"] * u + b["phase"])
        tilt = 0.08 * math.cos(tau * b["bob"] * u + b["phase"])
        draw_bird(frame, bx, by, b["scale"], wing_ang, tilt=tilt, color=b["color"])

    trees = [
        (110,  470, 275, 195, 1.0, 0.0),
        (248,  472, 225, 175, 0.85, 0.9),
        (365,  474, 175, 145, 0.70, 1.8),
        (600,  474, 165, 140, 0.68, 2.7),
        (815,  474, 178, 150, 0.72, 3.5),
        (985,  472, 232, 180, 0.88, 1.4),
        (1140, 470, 285, 200, 1.0, 2.3),
    ]
    for idx, (tx, ty, th, tw, sw_k, ph) in enumerate(trees):
        sway = (7.5 * math.sin(tau * 4 * u + ph) + 2.8 * math.sin(tau * 9 * u + ph * 1.5)) * sw_k
        draw_swaying_tree(frame, tx, ty, th, tw, sway, seed=idx)

    leaf_wrap = WIDTH + 100
    for lf in assets["leaves"]:
        lx = int(round(((lf["x0"] + lf["laps"] * leaf_wrap * u) % leaf_wrap) - 50.0))
        ly = int(round(lf["y0"] + lf["amp_y"] * math.sin(tau * lf["bob"] * u + lf["phase"])))
        ang = math.degrees(0.6 * math.sin(tau * 12 * u + lf["phase"]))
        cv2.ellipse(frame, (lx, ly), (5, 2), ang, 0, 360, lf["col"], -1, cv2.LINE_AA)

    frame[452:720] = assets["deck_and_wall"]
    for py1, py2, px1, px2, patch, pmask in assets["chimney_patches"]:
        roi = frame[py1:py2, px1:px2]
        roi[pmask] = patch[pmask]

    smoke_sprites = assets["smoke_sprites"]
    n_smoke_sizes = len(smoke_sprites)
    for pot_x, pot_y, ph in [(1216, 233, 0.0), (1254, 233, 0.45), (64, 243, 0.25)]:
        for j in range(8):
            p = (u * 5.0 + j / 8.0 + ph) % 1.0
            sx = pot_x + p * 68.0 + 9.0 * math.sin(tau * p * 2.0 + ph)
            sy = pot_y - p * 115.0
            s_idx = min(n_smoke_sizes - 1, int(p * n_smoke_sizes))
            sb, sa = smoke_sprites[s_idx]
            blend_sprite(frame, sb, sa, sx, sy, alpha_mul=0.36 * math.sin(math.pi * p))

    amp_pulse = max(beat, 0.5 + 0.5 * math.sin(tau * 28 * u))
    draw_vox_amp(frame, 188, 584, scale=1.08, pulse=amp_pulse)
    draw_vox_amp(frame, 1092, 584, scale=1.06, pulse=amp_pulse)

    draw_80s_synth_rig(frame, 775, 578, u, beat=beat)
    draw_80s_backup_dancer(frame, 365, 628, u, style="dancer", phase=0.2)
    draw_80s_backup_dancer(frame, 925, 628, u, style="bartender", phase=1.4)

    mouth_x, mouth_y = draw_rick_astley(frame, 635, 666, u, sing_open=sing_open, beat=beat)
    draw_boom_mic_stand(frame, 692, 672, 520, mouth_x + 20, mouth_y + 10)

    for m in assets["motes"]:
        mx = int(round(m["cx"] + m["rx"] * math.cos(tau * m["cycles"] * u + m["phase"])))
        my = int(round(m["cy"] + m["ry"] * math.sin(tau * m["cycles"] * u + m["phase"])))
        cv2.circle(frame, (mx, my), m["r"], (215, 245, 255), -1, cv2.LINE_AA)

    for n in assets["notes"]:
        p = (u * n["cycles"] + n["phase"]) % 1.0
        nx = int(round(n["x"] + 12.0 * math.sin(tau * p)))
        ny = int(round(n["y"] - p * 85.0))
        na = 0.68 * math.sin(math.pi * p)
        draw_music_note(frame, nx, ny, n["scale"], na, kind=n["kind"])

    if beat > 0.72:
        zoom = 1.0 + 0.018 * (beat - 0.72) / 0.28
        M = cv2.getRotationMatrix2D((WIDTH * 0.5, HEIGHT * 0.5), 0, zoom)
        frame = cv2.warpAffine(frame, M, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT)

    return frame


# ==============================================================================
# 5. CHOREOGRAPHED KINETIC LYRIC OVERLAY + DIRECT FFMPEG RENDERER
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


PUNCH_WORDS = {"never", "gonna", "give", "up", "down", "desert", "cry", "goodbye", "hurt", "lie", "love", "rules"}


class RickLyricChoreographer:
    """Computes clean auto-fitted multi-row layouts and renders solid 3D/chrome/gold FX."""

    def __init__(self, aligned_result: Dict[str, Any], font_manager: FontManager):
        self.fm = font_manager
        self.glyphs = GlyphRenderer(font_manager)
        self.lines_raw = aligned_result.get("lines", [])
        self.total_dur = max(1.0, float(aligned_result.get("metadata", {}).get("total_duration", 30.0)))
        self.singing_start = float(aligned_result.get("metadata", {}).get("singing_start", 18.0))
        self.laid_out: List[LaidOutLine] = self._layout_all_lines()

    def _layout_all_lines(self) -> List[LaidOutLine]:
        out: List[LaidOutLine] = []
        n = len(self.lines_raw)
        max_row_w = WIDTH - 170

        for idx, line in enumerate(self.lines_raw):
            words = line["words"]
            txt_l = line["text"].lower()
            is_chorus = ("never gonna" in txt_l) or ("give you up" in txt_l)
            font_name = "Anton" if is_chorus else "Bebas Neue"
            target_size = 68 if is_chorus else 62
            min_size = 46

            chosen_size = target_size
            split_rows: List[List[Dict[str, Any]]] = [words]

            while chosen_size >= min_size:
                space_w = max(16, int(chosen_size * 0.38))
                widths = [self.glyphs.measure_text(w["word"], font_name, chosen_size)[0] for w in words]
                total_w = sum(widths) + space_w * max(0, len(words) - 1)
                if total_w <= max_row_w:
                    split_rows = [words]
                    break
                chosen_size -= 4
            else:
                chosen_size = 54 if is_chorus else 50
                mid = (len(words) + 1) // 2
                split_rows = [words[:mid], words[mid:]] if len(words) > 2 else [words]

            space_w = max(16, int(chosen_size * 0.38))
            rows_positioned: List[List[Tuple[Dict[str, Any], int, int, int]]] = []
            y_start = 80 if len(split_rows) == 2 else 102
            row_step = int(chosen_size * 1.22)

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

        # Clean intro title card before vocals start (no "[instrument only]" text anywhere)
        if t < max(0.0, self.singing_start - 0.35):
            fade_in = clamp01(t / 1.2)
            fade_out = clamp01((self.singing_start - 0.35 - t) / 0.8)
            op = min(fade_in, fade_out)
            if op > 0.02:
                title_g = self.glyphs.render_glyph(
                    "RICK ASTLEY", font_name="Righteous", size=86, fill_style="chrome",
                    outline_w=6, outline_color="black", depth_3d=12, color_3d="hot_pink", t=t
                )
                sub_g = self.glyphs.render_glyph(
                    "NEVER GONNA GIVE YOU UP", font_name="Bebas Neue", size=50, fill_style="gold",
                    outline_w=5, outline_color="black", depth_3d=7, color_3d="violet", t=t
                )
                tx = (WIDTH - title_g.shape[1]) // 2
                ty = 56
                PostFX.glow(frame, title_g[..., 3], tx, ty, color="hot_pink", radius=27)
                blend_bgra(frame, title_g, tx, ty, opacity=op)
                blend_bgra(frame, sub_g, (WIDTH - sub_g.shape[1]) // 2, ty + title_g.shape[0] - 8, opacity=op)
                PostFX.glints(frame, [(tx + 35, ty + 25), (tx + title_g.shape[1] - 35, ty + 32)], t)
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
            slide_y = int(round((1.0 - ease_out_back(in_p)) * 18))

            for row in active_line.rows:
                for w_dict, cx, cy, _ in row:
                    ws, we = w_dict["start"], w_dict["end"]
                    w_txt = w_dict["word"]
                    w_clean = re.sub(r"[^a-z]+", "", w_txt.lower())
                    is_punch = active_line.is_chorus and (w_clean in PUNCH_WORDS)

                    if t < ws:
                        fill_st, col, glow_on, depth = "solid", "white", False, 5
                        scale = 1.0
                        chromatic_on = False
                    elif ws <= t <= we:
                        wp = (t - ws) / max(0.05, we - ws)
                        scale = 1.10 + 0.06 * math.sin(min(1.0, wp * 2.2) * math.pi)
                        if active_line.is_chorus:
                            fill_st = "rainbow" if is_punch else "chrome"
                            col = "gold"
                            glow_on = True
                            glow_col = "hot_pink" if is_punch else "cyber_cyan"
                            depth = 9
                            chromatic_on = (is_punch and wp < 0.45)
                        else:
                            fill_st = "gold"
                            col = "gold"
                            glow_on = True
                            glow_col = "gold"
                            depth = 7
                            chromatic_on = False
                    else:
                        fill_st = "gold" if active_line.is_chorus else "solid"
                        col = "mint"
                        glow_on = False
                        depth = 5
                        scale = 1.0
                        chromatic_on = False

                    glyph = self.glyphs.render_glyph(
                        w_txt,
                        font_name=active_line.font_name,
                        size=active_line.font_size,
                        fill_style=fill_st,
                        color=col,
                        outline_w=5,
                        outline_color="black",
                        depth_3d=depth,
                        color_3d="hot_pink" if active_line.is_chorus else (55, 45, 85),
                        t=t,
                        bevel=True,
                    )

                    if chromatic_on:
                        glyph = PostFX.chromatic(glyph, shift=5)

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
                        if is_punch and wp < 0.55:
                            PostFX.shockwave(frame, cx, cy + slide_y, wp / 0.55, max_r=170, color="cyber_cyan")
                        if active_line.is_chorus or beat > 0.6:
                            PostFX.glints(frame, [(cx - glyph.shape[1] // 3, cy - 18), (cx + glyph.shape[1] // 3, cy + 12)], t)

        return line_ptr


def render_music_video(
    aligned_result: Dict[str, Any],
    audio_path: str,
    out_mp4: str,
    show_hud: bool = False,
    offline_fonts: bool = False,
):
    fm = FontManager(FONTS_CACHE_DIR, allow_download=not offline_fonts)
    fm.prefetch_pack(["Bebas Neue", "Anton", "Righteous"])

    print("[*] Building rooftop stage & Rick Astley scene assets...")
    scene_assets = build_scene_assets()
    print("[*] Extracting audio bass envelope for beat-reactive FX...")
    audio_env = AudioEnvelope(audio_path, fps=FPS)
    print("[*] Laying out lyric cues & warming font metrics...")
    choreo = RickLyricChoreographer(aligned_result, fm)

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

            frame = render_rick_stage_frame(t, scene_assets, beat=beat, sing_open=smooth_sing)
            line_ptr = choreo.render_overlay(frame, t, beat=beat, line_ptr=line_ptr)

            if show_hud:
                mm, ss = int(t // 60), t % 60
                cv2.putText(
                    frame, f"{mm:02d}:{ss:05.2f} | beat={beat:.2f} | loop_u={(t % LOOP_DURATION_SEC)/LOOP_DURATION_SEC:.2f}",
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

    print(f"[+] Full music video exported in {time.time() - t0:.2f}s -> {out_mp4}")


# ==============================================================================
# 6. CLI ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="End-to-end Rick Astley AI-Aligned Kinetic Rooftop Music Video Maker")
    parser.add_argument("--audio", default="rick_astley.mp3", help="Input audio file (default: rick_astley.mp3)")
    parser.add_argument("--lyrics", default=None, help="Optional lyrics .txt override (defaults to hardcoded Rick Astley lyrics)")
    parser.add_argument("--out", default="rick_astley_music_video.mp4", help="Output MP4 filename")
    parser.add_argument("--aligned-json", default=None, help="Path to save/load aligned JSON")
    parser.add_argument("--force-align", action="store_true", help="Re-run Demucs + CTC alignment even if JSON exists")
    parser.add_argument("--force-stem", action="store_true", help="Re-run Demucs even if cached vocal stem exists")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs model (htdemucs or htdemucs_ft)")
    parser.add_argument("--offline-fonts", action="store_true", help="Skip Google Fonts download and use local/system fonts")
    parser.add_argument("--hud", action="store_true", help="Show subtle timestamp/loop debug HUD at bottom-left")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        raise FileNotFoundError(
            f"Could not find '{args.audio}' in {BASE_DIR}. Please run this script in the folder containing rick_astley.mp3 or pass --audio."
        )

    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics_text = f.read()
    else:
        lyrics_text = DEFAULT_RICK_LYRICS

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
