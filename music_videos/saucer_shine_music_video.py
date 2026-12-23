
#!/usr/bin/env python3
"""
saucer_shine_music_video.py
===========================
Self-contained end-to-end "Saucer Shine & Bigfoot Shoes" Music Video Generator:
  1. Separates vocals with Demucs & runs 20ms CTC forced alignment (MMS-300M)
     on song.mp3 + hardcoded lyrics (cached in ./models_cache, ./stems_cache,
     and song_aligned.json).
  2. Renders a 4-5 minute evolving procedural 1280x720 psychedelic desert-backyard
     & cosmic bay party synced to 104 BPM + live bass envelope:
       - 5-Act sky evolution (Mango Sunset -> Tangerine Twilight -> Purple Shade
         & Moonrise -> Lavender Haze Liquid Dream -> Cosmic Aurora & Dawn)
       - Glowing Doughnut UFO + swirling tangerine/rainbow Tractor Beam
       - Full Cryptid Cast: Bigfoot (mango tea -> beam boogie), 3 Little Martians
         in velvet shoes spinning vinyl, Loch Ness Nessie in sunglasses in the bay,
         Mothman with a cosmic banjo, Chupacabra with lemonade, and Yeti tapping
         his feet on a giant spotted mushroom seat!
  3. Composites a 67-Google-Font per-word kinetic karaoke typography collage with
     cap-height normalization, 8 procedural psychedelic shaders, 3D extrusions,
     glows, glints, and shockwaves, muxed straight with song.mp3.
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
# HARDCODED LYRICS & SONG CONSTANTS ("Saucer Shine & Bigfoot Shoes", 104 BPM)
# ==============================================================================
DEFAULT_SAUCER_LYRICS = """Saw Bigfoot sipping mango tea,
Beside a flying saucer tree!
Three little martians in velvet shoes,
Spinning vinyl and singing the blues!
Look at the sky, oh my oh my,
A glowing doughnut floating high!
Sasquatch waves with a giant grin,
"Hey tell me, what is going on?!"

Whoa-oh, what is going on?
Dancing on the lawn till dawn!
Bigfoot's boogieing in the beam,
Sweeter than a tangerine!
Aliens smiling ear to ear,
Cryptid party of the year!
Shine on, sweet saucer shine!

Loch Ness Nessie popped out the bay,
Wearing sunglasses, yelling "Hooray!"
Mothman fluttered to the lemon stand,
With a cosmic banjo in his hand!
Chupacabra brought the lemonade,
Dancing softly in the purple shade!
Yeti's laughing on a mushroom seat,
Tapping fuzzy rhythm with his feet!

Whoa-oh, what is going on?
Dancing on the lawn till dawn!
Bigfoot's boogieing in the beam,
Sweeter than a tangerine!
Aliens smiling ear to ear,
Cryptid party of the year!
Shine on, sweet saucer shine!

Maybe we're dreaming in lavender haze,
Floating like honey through starry-eyed days!
No need to panic, no reason to hide,
Hop in the saucer and go for a ride!

Whoa-oh, what is going on?
Dancing on the lawn till dawn!
Bigfoot's boogieing in the beam,
Sweeter than a tangerine!
Aliens smiling ear to ear,
Cryptid party of the year!
Shine on, sweet saucer shine!

Bigfoot's jamming in the tractor beam!
Mothman's floating in a cosmic dream!
Nessie's grooving in the silver light!
Everything is gonna be alright!
Yeah, what is going on tonight?!"""

WIDTH = 1280
HEIGHT = 720
FPS = 30.0
BPM = 104.0
BEAT_HZ = BPM / 60.0
SKY_H = 492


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
# 2. 67-FONT PSYCHEDELIC TYPOGRAPHY & BGR-NATIVE FX ENGINE
# ==============================================================================
FONT_POOLS: Dict[str, List[str]] = {
    "groovy_bubble": [
        "Rubik Bubbles", "Modak", "Bagel Fat One", "Cherry Bomb One", "Caprasimo",
        "Shrikhand", "Chicle", "Corben", "Barrio", "Oi",
    ],
    "retro_psychedelic": [
        "Righteous", "Fascinate Inline", "Bungee Shade", "Bowlby One SC", "Fontdiner Swanky",
        "Concert One", "Rammetto One", "Lobster", "Yellowtail", "Pacifico",
    ],
    "cryptid_monster": [
        "Creepster", "Eater", "Rubik Beastly", "Butcherman", "Nosifer",
        "Frijole", "Irish Grover", "Jolly Lodger", "Griffy", "Mystery Quest",
    ],
    "fuzzy_chunky": [
        "Titan One", "Luckiest Guy", "Bangers", "Boogaloo", "Chewy",
        "Fredoka", "Lilita One", "Chango", "Spicy Rice", "Slackey",
    ],
    "cosmic_scifi": [
        "Orbitron", "Audiowide", "Monoton", "Bungee", "Russo One",
        "Chakra Petch", "Black Ops One", "Syncopate", "Press Start 2P",
    ],
    "desert_folk": [
        "Rye", "Alfa Slab One", "Smokum", "Sancreek", "Peralta",
        "Ranchers", "Bevan", "Arvo", "Ultra",
    ],
    "sweet_script": [
        "Kaushan Script", "Oleo Script", "Berkshire Swash", "Courgette",
        "Satisfy", "Cookie", "Merienda", "Caveat Brush",
    ],
}

ALL_67_FONTS: List[str] = [f for pool in FONT_POOLS.values() for f in pool]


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


def lerp_bgr(c1: Tuple[float, float, float], c2: Tuple[float, float, float], t: float) -> Tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def parse_color_bgr(c: Any, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if isinstance(c, (tuple, list)) and len(c) >= 3:
        return int(c[0]), int(c[1]), int(c[2])
    if isinstance(c, str):
        c = c.strip().lower()
        palette_bgr = {
            "white": (255, 255, 255),
            "cream": (222, 245, 255),
            "silver": (242, 234, 228),
            "black": (16, 12, 22),
            "plum_dark": (48, 22, 42),
            "tangerine": (32, 148, 255),
            "mango": (45, 198, 255),
            "lavender": (248, 175, 212),
            "orchid": (218, 95, 248),
            "martian_lime": (118, 252, 165),
            "cyber_cyan": (255, 238, 45),
            "gold": (48, 218, 255),
            "hot_pink": (158, 56, 255),
            "blues_ice": (255, 215, 130),
            "deep_indigo": (112, 34, 48),
            "crimson": (64, 44, 238),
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
    """Fast tight-bbox int32-safe alpha blender (never overflows at a=255)."""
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


def add_glow_patch(dst: np.ndarray, patch_bgr: np.ndarray, cx: int, cy: int, intensity: float = 1.0):
    """Safely adds a pre-rendered BGR glow patch centered at (cx, cy) clipped to screen bounds."""
    if intensity <= 0.01:
        return
    ph, pw = patch_bgr.shape[:2]
    x1 = cx - pw // 2
    y1 = cy - ph // 2
    x2 = x1 + pw
    y2 = y1 + ph
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(dst.shape[1], x2), min(dst.shape[0], y2)
    if dx2 <= dx1 or dy2 <= dy1:
        return
    sx1, sy1 = dx1 - x1, dy1 - y1
    sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
    roi = dst[dy1:dy2, dx1:dx2]
    scaled = np.clip(patch_bgr[sy1:sy2, sx1:sx2].astype(np.float32) * intensity, 0, 255).astype(np.uint8)
    cv2.add(roi, scaled, dst=roi)


class FontManager:
    """Downloads & caches 67+ Google Fonts .ttf files in parallel with safe fallbacks."""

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
        candidate_urls = [
            f"https://fonts.googleapis.com/css?family={encoded}",
            f"https://fonts.googleapis.com/css?family={encoded}:700",
        ]
        for url in candidate_urls:
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    css = resp.read().decode("utf-8", errors="ignore")
                links = re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+\.(?:ttf|otf))\)", css)
                if links:
                    dest = self.dir / f"{slug}.ttf"
                    with urllib.request.urlopen(urllib.request.Request(links[-1], headers=headers), timeout=4.5) as font_resp:
                        data = font_resp.read()
                    if len(data) > 1000:
                        # Sanity-test load in Pillow before accepting
                        dest.write_bytes(data)
                        ImageFont.truetype(str(dest), 32)
                        self.fonts[slug] = str(dest)
                        return str(dest)
            except Exception:
                continue

        self.failed_slugs.add(slug)
        return None

    def prefetch_pack(self, families: Sequence[str]):
        if not self.allow_download:
            print(f"[Fonts] Offline mode -> using local/system fonts ({len(self.fonts)} cached)")
            return
        missing = [
            f for f in families
            if re.sub(r"[^a-z0-9]", "", f.lower()) not in self.fonts
            and re.sub(r"[^a-z0-9]", "", f.lower()) not in self.failed_slugs
        ]
        if missing:
            print(f"[Fonts] Fetching {len(missing)} psychedelic/cryptid Google Fonts in parallel...")
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(self.fetch, missing))
        ok_cnt = sum(1 for f in families if re.sub(r"[^a-z0-9]", "", f.lower()) in self.fonts)
        print(f"[Fonts] Ready: {ok_cnt}/{len(families)} curated display fonts loaded from {self.dir}")

    def get_font_path(self, font_name: str = "Righteous") -> str:
        slug = re.sub(r"[^a-z0-9]", "", (font_name or "Righteous").lower())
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
            try:
                self.pil_cache[key] = ImageFont.truetype(path, size)
            except Exception:
                self.pil_cache[key] = ImageFont.truetype(self._sys_fallback, size)
        return self.pil_cache[key]


class TextureEngine:
    """Vectorized BGR procedural shaders for Sun-Drenched Psychedelic Fuzz-Rock."""

    STATIC_SHADERS = {
        "solid", "tangerine_dream", "lavender_haze", "martian_lime",
        "silver_moon", "honey_gold", "blues_indigo",
    }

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

        if style == "tangerine_dream":
            horizon = 0.48
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([42.0 + 115.0 * ny, 195.0 + 58.0 * ny, np.full_like(ny, 255.0)], axis=-1),
                np.stack([48.0 + 55.0 * ny, 92.0 + 70.0 * ny, 252.0 - 20.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0022) * 165.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "lavender_haze":
            horizon = 0.50
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([255.0 - 15.0 * ny, 210.0 + 42.0 * ny, 232.0 + 23.0 * ny], axis=-1),
                np.stack([242.0 - 30.0 * ny, 98.0 + 82.0 * ny, 218.0 + 28.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0022) * 155.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "martian_lime":
            horizon = 0.50
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([168.0 + 75.0 * ny, np.full_like(ny, 255.0), 140.0 + 95.0 * ny], axis=-1),
                np.stack([185.0 + 55.0 * ny, 220.0 - 45.0 * ny, 35.0 + 55.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0020) * 160.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "silver_moon":
            horizon = 0.50
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([255.0 - 12.0 * ny, 240.0 + 15.0 * ny, 224.0 + 30.0 * ny], axis=-1),
                np.stack([218.0 - 40.0 * ny, 165.0 + 40.0 * ny, 145.0 + 50.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0018) * 185.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "honey_gold":
            horizon = 0.48
            bgr = np.where(
                ny[..., None] < horizon,
                np.stack([46.0 + 135.0 * ny, 210.0 + 44.0 * ny, np.full_like(ny, 255.0)], axis=-1),
                np.stack([22.0 + 40.0 * ny, 138.0 + 82.0 * ny, 235.0 - 25.0 * ny], axis=-1),
            )
            glare = np.exp(-((ny - horizon) ** 2) / 0.0020) * 175.0
            return np.clip(bgr + glare[..., None], 0, 255).astype(np.uint8)

        if style == "blues_indigo":
            bgr = np.stack([
                np.full_like(ny, 252.0),
                172.0 + 78.0 * (1.0 - ny),
                58.0 + 125.0 * np.sin(nx * math.pi),
            ], axis=-1)
            return np.clip(bgr, 0, 255).astype(np.uint8)

        if style == "cosmic_rainbow":
            wave = 0.14 * np.sin(ny * 7.0 + t * 3.5)
            hue = (nx * 1.15 + ny * 0.45 + wave - t * 0.55) % 1.0
            r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0.0, 1.0)
            g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0.0, 1.0)
            b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0.0, 1.0)
            # Keep pastel-bright psychedelia (avoid overly dark bands)
            rgb = 0.22 + 0.78 * np.stack([b, g, r], axis=-1)
            return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

        if style == "fire_fuzz":
            v = (
                np.sin(xx * 0.055 + t * 3.2)
                + np.sin(yy * 0.065 + t * 5.0)
                + np.sin((xx + yy) * 0.045 + t * 4.1)
            ) / 3.0
            heat = np.clip(0.60 + 0.40 * v + (ny - 0.45) * 0.75, 0.0, 1.0)
            return np.stack([
                np.clip((heat - 0.58) * 2.8, 0.25, 1.0) * 255,
                np.clip((heat - 0.22) * 2.3, 0.15, 1.0) * 255,
                np.clip(heat * 2.8, 0.4, 1.0) * 255,
            ], axis=-1).astype(np.uint8)

        out = np.empty((h, w, 3), dtype=np.uint8)
        out[...] = base_bgr
        return out


class GlyphRenderer:
    """Renders tight-cropped BGRA word sprites with cached masks, bevels, outlines & 3D depth."""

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
        d = ImageDraw.Draw(Image.new("L", (8, 8)))
        b = d.textbbox((0, 0), text, font=font)
        tw = max(1, b[2] - b[0])
        th = max(1, b[3] - b[1])
        pad_x = int(size * 0.42) + 16
        pad_y = int(size * 0.42) + 16

        w = tw + pad_x * 2
        h = th + pad_y * 2
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x - b[0], pad_y - b[1]), text, font=font, fill=255)

        arr = np.array(img, dtype=np.uint8)
        ys, xs = np.where(arr > 0)
        if len(xs) > 0:
            x0, x1 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 11)
            y0, y1 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 11)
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
        pad = max(outline_w + depth_3d + 10, 14)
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
        font_name: str = "Righteous",
        size: int = 56,
        fill_style: str = "solid",
        color: Any = "cream",
        outline_w: int = 5,
        outline_color: Any = "plum_dark",
        depth_3d: int = 0,
        color_3d: Any = "hot_pink",
        t: float = 0.0,
        bevel: bool = True,
    ) -> np.ndarray:
        is_static = (fill_style in TextureEngine.STATIC_SHADERS)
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
            fill = np.clip(fill.astype(np.float32) + diff[..., None] * 0.32, 0, 255).astype(np.uint8)

        blend_bgra(canvas, np.dstack([fill, mask]), pad, pad)
        if is_static:
            self.static_cache[skey] = canvas
        return canvas


class PostFX:
    """Fast BGR post-effects: chromatic split, psychedelic glow, shockwaves, glints."""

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
    def glow(bg: np.ndarray, alpha_mask: np.ndarray, x: int, y: int, color: Any = "tangerine", radius: int = 21) -> np.ndarray:
        col = np.array(parse_color_bgr(color), dtype=np.float32)
        k = radius | 1
        blurred = cv2.GaussianBlur(alpha_mask, (k, k), 0).astype(np.float32) / 255.0
        glow_bgr = np.clip(blurred[..., None] * col, 0, 255).astype(np.uint8)
        return blend_bgra(bg, np.dstack([glow_bgr, (blurred * 190).astype(np.uint8)]), x, y)

    @staticmethod
    def shockwave(bg: np.ndarray, cx: int, cy: int, progress: float, max_r: int = 180, color: Any = "tangerine"):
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
            c = (int(205 + 50 * pulse), 255, 255)
            cv2.line(bg, (px - sz, py), (px + sz, py), c, 2, cv2.LINE_AA)
            cv2.line(bg, (px, py - sz), (px, py + sz), c, 2, cv2.LINE_AA)
            cv2.circle(bg, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)


class AudioEnvelope:
    """Extracts per-frame normalized low-end fuzz-bass energy straight via FFmpeg."""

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
                    energy[i] = float(np.mean(spec[:14]))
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
# 3. EVOLVING PSYCHEDELIC SCENE DIRECTOR & PROCEDURAL WORLD ASSETS
# ==============================================================================
class SaucerSceneDirector:
    """Maps lyric landmarks to the 5-Act sky evolution & cryptid story cues."""

    def __init__(self, aligned_result: Dict[str, Any]):
        lines = aligned_result.get("lines", [])
        total_dur = max(20.0, float(aligned_result.get("metadata", {}).get("total_duration", 250.0)))
        self.total_dur = total_dur

        def find_line_t(substrings: Sequence[str], default_frac: float) -> float:
            for ln in lines:
                txt = ln["text"].lower()
                if any(s in txt for s in substrings):
                    return float(ln["start"])
            return total_dur * default_frac

        self.t_ufo_appear = find_line_t(["look at the sky", "doughnut"], 0.10)
        self.t_sasquatch_wave = find_line_t(["sasquatch waves"], 0.13)
        self.t_chorus1 = find_line_t(["whoa-oh", "what is going on"], 0.16)
        self.t_nessie = find_line_t(["nessie", "popped out"], 0.34)
        self.t_mothman = find_line_t(["mothman", "lemon stand"], 0.38)
        self.t_chupacabra = find_line_t(["chupacabra", "lemonade"], 0.42)
        self.t_yeti = find_line_t(["yeti", "mushroom seat"], 0.46)
        self.t_bridge = find_line_t(["lavender haze", "dreaming"], 0.64)
        self.t_hop_in = find_line_t(["hop in the saucer"], 0.70)
        self.t_outro = find_line_t(["jamming in the tractor", "cosmic dream"], 0.85)

        self.hooray_times: List[float] = []
        self.beam_surge_times: List[float] = []
        self.star_times: List[float] = []

        for ln in lines:
            for w in ln.get("words", []):
                wl = re.sub(r"[^a-z']+", "", w["word"].lower())
                ws = float(w["start"])
                if wl in ("hooray", "yeah", "alright", "whoa-oh", "whoa"):
                    self.hooray_times.append(ws)
                if wl in ("beam", "shine", "saucer", "doughnut", "tangerine", "tractor"):
                    self.beam_surge_times.append(ws)
                if wl in ("starry-eyed", "starry", "cosmic", "silver", "twinkle"):
                    self.star_times.append(ws)

    @staticmethod
    def _pulse(t: float, times: Sequence[float], attack: float = 0.12, hold: float = 0.6, decay: float = 1.0) -> float:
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

    def sky_phase(self, t: float) -> Tuple[float, float, float, float]:
        """Returns (darkness, lavender_haze, aurora_amt, dawn_amt) smoothly evolving over the whole song."""
        p = clamp01(t / max(1.0, self.total_dur))
        # Sunset -> Twilight -> Night -> Lavender Haze Bridge -> Aurora & Golden Dawn
        darkness = smoothstep((t - self.t_ufo_appear + 4.0) / max(12.0, self.t_nessie - self.t_ufo_appear + 6.0))
        if t > self.t_outro:
            dawn_amt = smoothstep((t - self.t_outro) / max(10.0, self.total_dur - self.t_outro))
        else:
            dawn_amt = 0.0

        haze_in = smoothstep((t - (self.t_bridge - 3.0)) / 5.0)
        haze_out = 1.0 - 0.55 * smoothstep((t - (self.t_outro - 6.0)) / 8.0)
        lavender_haze = clamp01(haze_in * haze_out + 0.18 * math.sin(p * math.pi))

        aurora_amt = smoothstep((t - (self.t_chorus1 + 4.0)) / 18.0) * (0.45 + 0.55 * lavender_haze)
        return darkness, lavender_haze, aurora_amt, dawn_amt

    def beam_strength(self, t: float) -> float:
        base = smoothstep((t - (self.t_chorus1 - 1.5)) / 3.0)
        surge = self._pulse(t, self.beam_surge_times, attack=0.15, hold=0.75, decay=1.2)
        bridge_boost = 0.35 * smoothstep((t - self.t_hop_in) / 3.0) * (1.0 - smoothstep((t - (self.t_outro + 6.0)) / 6.0))
        return clamp01(0.15 + 0.62 * base + 0.28 * surge + bridge_boost)

    def ufo_presence(self, t: float) -> float:
        return smoothstep((t - (self.t_ufo_appear - 4.0)) / 4.5)

    def nessie_height(self, t: float) -> float:
        # Subtle peekaboo ripple before Verse 2, then pops out proudly!
        pre = 0.18 * (0.5 + 0.5 * math.sin(t * 0.45))
        pop = smoothstep((t - (self.t_nessie - 0.8)) / 1.4)
        return max(pre, pop)

    def hooray_boost(self, t: float) -> float:
        return self._pulse(t, self.hooray_times, attack=0.10, hold=0.65, decay=0.9)

    def shooting_stars(self, t: float) -> List[Tuple[float, float, float]]:
        stars = []
        for idx, ev in enumerate(self.star_times):
            dt = t - ev
            if 0.0 <= dt <= 1.2:
                stars.append((dt / 1.2, 980.0 - (idx % 3) * 190.0, 52.0 + (idx % 2) * 35.0))
        cyc = t % 19.0
        if 8.0 <= cyc <= 9.15 and t > self.t_chorus1:
            stars.append(((cyc - 8.0) / 1.15, 890.0, 62.0))
        return stars


def make_radial_glow(w: int, h: int, color_bgr: Tuple[int, int, int], sigma_x: float, sigma_y: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    g = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - cy) ** 2) / (2.0 * sigma_y ** 2)))
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.clip(g * color_bgr[c], 0, 255).astype(np.uint8)
    return out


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


def build_scene_assets(aligned_result: Dict[str, Any]) -> Dict[str, Any]:
    # Precompute distant desert mesa mask & hill silhouettes
    mesa_mask = np.zeros((SKY_H, WIDTH), dtype=np.uint8)
    mesa_pts = np.array([
        [0, SKY_H], [0, 392], [58, 392], [95, 342], [215, 342], [255, 396],
        [345, 396], [390, 354], [472, 354], [520, 405], [645, 405],
        [710, 368], [805, 368], [860, 412], [975, 412], [1035, 360],
        [1140, 360], [1195, 402], [1280, 394], [1280, SKY_H],
    ], dtype=np.int32)
    cv2.fillPoly(mesa_mask, [mesa_pts], 255, cv2.LINE_AA)

    hill_mask = np.zeros((SKY_H, WIDTH), dtype=np.uint8)
    xs = np.arange(WIDTH, dtype=np.float32)
    ys = 442.0 - 24.0 * np.sin(xs * 0.0055 + 0.3) - 12.0 * np.cos(xs * 0.013)
    hill_pts = np.vstack([
        np.column_stack([xs, ys]),
        np.array([[WIDTH - 1, SKY_H - 1], [0, SKY_H - 1]], dtype=np.float32),
    ]).astype(np.int32)
    cv2.fillPoly(hill_mask, [hill_pts], 255, cv2.LINE_AA)

    # Lawn mask (curves gracefully around the Shining Bay Cove on the right!)
    lawn_y0 = 460
    lawn_h = HEIGHT - lawn_y0
    lawn_mask = np.zeros((lawn_h, WIDTH), dtype=np.uint8)
    shore_pts = [
        [0, 12], [280, 18], [580, 22], [790, 20],
        [875, 24], [912, 48], [895, 76], [925, 102],
        [1035, 118], [1165, 126], [1280, 130],
        [1280, lawn_h], [0, lawn_h],
    ]
    cv2.fillPoly(lawn_mask, [np.array(shore_pts, dtype=np.int32)], 255, cv2.LINE_AA)

    # Pre-seeded stars & fireflies / honey particles
    rng = np.random.default_rng(42069)
    stars = [
        (
            int(rng.integers(12, WIDTH - 12)),
            int(rng.integers(10, 345)),
            2 if rng.random() > 0.84 else 1,
            float(rng.uniform(0.0, 6.28)),
        )
        for _ in range(145)
    ]

    fireflies = [
        {
            "x0": float(rng.uniform(40, WIDTH - 40)),
            "y0": float(rng.uniform(420, 695)),
            "ax": float(rng.uniform(18, 55)),
            "ay": float(rng.uniform(10, 28)),
            "fx": float(rng.uniform(0.25, 0.7)),
            "fy": float(rng.uniform(0.4, 0.95)),
            "ph": float(rng.uniform(0, 6.28)),
            "col": (90, 248, 255) if i % 3 == 0 else ((248, 175, 255) if i % 3 == 1 else (130, 255, 175)),
        }
        for i in range(38)
    ]

    beam_motes = [
        {
            "off": float(rng.uniform(-0.85, 0.85)),
            "spd": float(rng.uniform(0.28, 0.58)),
            "ph": float(rng.uniform(0.0, 1.0)),
            "sw": float(rng.uniform(2.0, 4.5)),
            "r": int(rng.integers(2, 5)),
        }
        for _ in range(28)
    ]

    # Precomputed low-res psychedelic plasma grid (160x320) for super-fast liquid sky
    gy, gx = np.mgrid[0:123, 0:320].astype(np.float32)
    gx_n = gx / 320.0
    gy_n = gy / 123.0

    # Pre-rendered soft glows
    sun_glow = make_radial_glow(320, 320, (85, 185, 255), 88.0, 88.0)
    ufo_glow = make_radial_glow(280, 160, (125, 175, 255), 76.0, 38.0)
    beam_pool_glow = make_radial_glow(290, 95, (78, 185, 255), 88.0, 26.0)
    mush_glow = make_radial_glow(96, 72, (235, 125, 255), 24.0, 18.0)
    stand_glow = make_radial_glow(180, 140, (85, 225, 255), 48.0, 36.0)

    return {
        "director": SaucerSceneDirector(aligned_result),
        "mesa_mask": mesa_mask,
        "hill_mask": hill_mask,
        "lawn_y0": lawn_y0,
        "lawn_mask": lawn_mask,
        "stars": stars,
        "fireflies": fireflies,
        "beam_motes": beam_motes,
        "gx_n": gx_n,
        "gy_n": gy_n,
        "sun_glow": sun_glow,
        "ufo_glow": ufo_glow,
        "beam_pool_glow": beam_pool_glow,
        "mush_glow": mush_glow,
        "stand_glow": stand_glow,
    }


# ==============================================================================
# 4. CHARACTER & PROP RENDERERS (7 CRYPTIDS + DOUGHNUT UFO + SAUCER TREE)
# ==============================================================================
def draw_flying_saucer_tree(img, base_x: int, base_y: int, t: float, beat: float, darkness: float):
    """Left-side gnarled cosmic tree with glowing miniature flying-saucer fruits."""
    sway = 5.5 * math.sin(t * 1.15) + 2.0 * math.sin(t * 2.7)
    shade_col = (54, 34, 62)

    # Trunk & roots
    trunk = np.array([
        [base_x - 24, base_y + 8], [base_x + 26, base_y + 8],
        [base_x + 14 + int(sway * 0.4), base_y - 165],
        [base_x - 16 + int(sway * 0.4), base_y - 165],
    ], dtype=np.int32)
    cv2.fillPoly(img, [trunk], (42, 46, 76), cv2.LINE_AA)
    cv2.line(img, (base_x, base_y - 110), (int(base_x - 65 + sway * 0.6), base_y - 188), (42, 46, 76), 14, cv2.LINE_AA)
    cv2.line(img, (base_x + 4, base_y - 130), (int(base_x + 76 + sway * 0.6), base_y - 196), (42, 46, 76), 13, cv2.LINE_AA)

    # Lush purple-emerald canopy clusters ("purple shade")
    clusters = [
        (-62, -205, 62, 42, (62, 72, 54)),
        (68, -212, 66, 44, (58, 68, 52)),
        (-28, -245, 72, 48, (72, 86, 56)),
        (36, -248, 68, 46, (68, 82, 54)),
        (4, -276, 62, 42, (82, 108, 64)),
    ]
    for ox, oy, rx, ry, col in clusters:
        cx = int(base_x + ox + sway)
        cy = int(base_y + oy)
        cv2.ellipse(img, (cx, cy + 8), (rx, ry), 0, 0, 360, shade_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx - 8, cy - 8), (int(rx * 0.58), int(ry * 0.52)), -12, 0, 360, (98, 138, 86), -1, cv2.LINE_AA)

    # Hanging mini "Flying Saucer" tree fruits/lanterns!
    fruits = [(-74, -158, 0.3), (78, -162, 1.9), (-18, -172, 3.4), (40, -184, 5.1)]
    for idx, (fx, fy, ph) in enumerate(fruits):
        pend = 4.0 * math.sin(t * 2.1 + ph)
        sx = int(base_x + fx + sway * 0.7 + pend)
        sy = int(base_y + fy)
        cv2.line(img, (sx, sy - 22), (sx, sy - 6), (84, 72, 92), 2, cv2.LINE_AA)
        glow_boost = 0.55 + 0.45 * darkness + 0.25 * beat
        rim_col = (
            min(255, int(135 * glow_boost)),
            min(255, int(235 * glow_boost)),
            min(255, int(255 * glow_boost)),
        ) if idx % 2 == 0 else (
            min(255, int(245 * glow_boost)),
            min(255, int(165 * glow_boost)),
            min(255, int(255 * glow_boost)),
        )
        cv2.ellipse(img, (sx, sy - 4), (10, 6), 0, 180, 360, (240, 248, 255), -1, cv2.LINE_AA)
        cv2.ellipse(img, (sx, sy), (18, 6), 0, 0, 360, rim_col, -1, cv2.LINE_AA)
        cv2.circle(img, (sx - 9, sy), 2, (255, 255, 255), -1)
        cv2.circle(img, (sx, sy + 1), 2, (255, 255, 255), -1)
        cv2.circle(img, (sx + 9, sy), 2, (255, 255, 255), -1)


def draw_lemonade_stand(img, cx: int, base_y: int, t: float, beat: float, glow_patch: np.ndarray, darkness: float):
    """Retro striped Lemon Stand with glowing fairy bulb string."""
    if darkness > 0.15:
        add_glow_patch(img, glow_patch, cx, base_y - 72, intensity=0.45 * darkness + 0.18 * beat)

    # Posts & counter
    cv2.rectangle(img, (cx - 46, base_y - 44), (cx + 46, base_y), (58, 92, 138), -1)
    cv2.rectangle(img, (cx - 48, base_y - 48), (cx + 48, base_y - 42), (96, 152, 206), -1)
    cv2.line(img, (cx - 42, base_y - 48), (cx - 42, base_y - 108), (74, 118, 168), 5)
    cv2.line(img, (cx + 42, base_y - 48), (cx + 42, base_y - 108), (74, 118, 168), 5)

    # Striped awning
    for k in range(6):
        ax1 = cx - 52 + k * 17
        ax2 = ax1 + 17
        col = (48, 224, 255) if k % 2 == 0 else (238, 246, 255)
        pts = np.array([[ax1 + 4, base_y - 122], [ax2 + 4, base_y - 122], [ax2, base_y - 102], [ax1, base_y - 102]], dtype=np.int32)
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        cv2.ellipse(img, ((ax1 + ax2) // 2, base_y - 102), (9, 5), 0, 0, 180, col, -1, cv2.LINE_AA)

    # Cute Lemonade pitcher & glass jar of lemons on counter
    cv2.rectangle(img, (cx - 28, base_y - 68), (cx - 10, base_y - 48), (110, 238, 255), -1)
    cv2.rectangle(img, (cx - 28, base_y - 68), (cx - 10, base_y - 48), (235, 250, 255), 1)
    cv2.circle(img, (cx + 16, base_y - 54), 5, (42, 225, 255), -1)
    cv2.circle(img, (cx + 25, base_y - 54), 5, (42, 225, 255), -1)
    cv2.circle(img, (cx + 20, base_y - 61), 5, (42, 225, 255), -1)

    # Fairy lights pulsing to 104 BPM
    for k in range(5):
        lx = cx - 36 + k * 18
        tw = 0.5 + 0.5 * math.sin(t * BEAT_HZ * math.pi * 2.0 + k * 1.1)
        bcol = (int(120 + 135 * tw), int(210 + 45 * tw), 255)
        cv2.circle(img, (lx, base_y - 98), 3, bcol, -1, cv2.LINE_AA)


def draw_turntable_stump(img, cx: int, base_y: int, t: float, beat: float):
    """Mossy tree stump holding a spinning vinyl deck & retro VU speaker."""
    # Stump
    stump = np.array([
        [cx - 34, base_y + 2], [cx + 34, base_y + 2],
        [cx + 26, base_y - 38], [cx - 26, base_y - 38],
    ], dtype=np.int32)
    cv2.fillPoly(img, [stump], (44, 62, 92), cv2.LINE_AA)
    cv2.ellipse(img, (cx, base_y - 38), (30, 8), 0, 0, 360, (66, 94, 128), -1, cv2.LINE_AA)

    # Turntable plinth & spinning vinyl LP
    cv2.rectangle(img, (cx - 32, base_y - 50), (cx + 32, base_y - 38), (58, 86, 134), -1)
    cv2.ellipse(img, (cx - 4, base_y - 50), (22, 7), 0, 0, 360, (22, 22, 28), -1, cv2.LINE_AA)
    spin_ang = t * 3.5
    hx = int(round((cx - 4) + 14 * math.cos(spin_ang)))
    hy = int(round((base_y - 50) + 4 * math.sin(spin_ang)))
    cv2.line(img, (cx - 4, base_y - 50), (hx, hy), (138, 146, 165), 1, cv2.LINE_AA)
    cv2.ellipse(img, (cx - 4, base_y - 50), (7, 3), 0, 0, 360, (52, 168, 255), -1, cv2.LINE_AA)
    # Tonearm
    cv2.line(img, (cx + 24, base_y - 51), (cx + 10, base_y - 48), (210, 218, 228), 2, cv2.LINE_AA)

    # Small side VU speaker
    sx = cx + 44
    cv2.rectangle(img, (sx - 12, base_y - 30), (sx + 12, base_y), (34, 34, 42), -1)
    sp_r = int(round(6 + 2.2 * beat))
    cv2.circle(img, (sx, base_y - 15), sp_r, (64, 68, 82), -1, cv2.LINE_AA)
    cv2.circle(img, (sx, base_y - 15), max(2, sp_r // 2), (240, 165, 255), -1, cv2.LINE_AA)


def draw_mushroom_seat(img, cx: int, base_y: int, t: float, beat: float, glow_patch: np.ndarray, darkness: float):
    """Giant polka-dot cosmic toadstool seat for Yeti."""
    if darkness > 0.15:
        add_glow_patch(img, glow_patch, cx, base_y - 42, intensity=0.45 * darkness + 0.25 * beat)
    # Cream stem
    stem = np.array([
        [cx - 22, base_y + 4], [cx + 22, base_y + 4],
        [cx + 16, base_y - 34], [cx - 16, base_y - 34],
    ], dtype=np.int32)
    cv2.fillPoly(img, [stem], (208, 228, 242), cv2.LINE_AA)
    # Spotted dome cap
    cv2.ellipse(img, (cx, base_y - 32), (50, 24), 0, 180, 360, (148, 48, 232), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, base_y - 32), (50, 8), 0, 0, 180, (112, 34, 178), -1, cv2.LINE_AA)
    for ox, oy, rx, ry in [(-24, -42, 7, 5), (0, -48, 8, 5), (24, -40, 7, 5), (-11, -36, 5, 4), (14, -36, 5, 4)]:
        cv2.ellipse(img, (cx + ox, base_y + oy), (rx, ry), 0, 0, 360, (226, 244, 255), -1, cv2.LINE_AA)


def draw_doughnut_ufo(
    img, t: float, beat: float, ufo_presence: float, beam_strength: float,
    director: SaucerSceneDirector, assets: Dict[str, Any]
):
    """Glowing glazed-doughnut flying saucer + swirling psychedelic tractor beam."""
    if ufo_presence <= 0.02:
        return

    tau = 2.0 * math.pi
    # Smoothly enters from upper horizon, glides in wide figure-8s over center lawn
    base_x = 695.0 + 72.0 * math.sin(t * 0.42) + 22.0 * math.sin(t * 1.1)
    hover_y = 252.0 + 14.0 * math.sin(t * 1.65) + 4.0 * math.sin(t * BEAT_HZ * tau)
    base_y = lerp(110.0, hover_y, ufo_presence)
    tilt = 0.07 * math.cos(t * 0.42)

    ux, uy = int(round(base_x)), int(round(base_y))

    # 1. Tractor Beam Cone (projects from doughnut hole down to Bigfoot & lawn)
    if beam_strength > 0.05:
        b_alpha = beam_strength * ufo_presence * (0.28 + 0.12 * beat)
        cone_pts = np.array([
            [ux - 26, uy + 10],
            [ux + 26, uy + 10],
            [ux + 128, 650],
            [ux - 128, 650],
        ], dtype=np.int32)
        overlay = img.copy()
        # Shift beam hue subtly from tangerine -> lavender -> rainbow across the song!
        _, lav, aur, _ = director.sky_phase(t)
        beam_col = lerp_bgr((65, 192, 255), (245, 155, 255), clamp01(lav + 0.3 * math.sin(t * 0.8)))
        cv2.fillPoly(overlay, [cone_pts], beam_col, cv2.LINE_AA)
        cv2.addWeighted(overlay, b_alpha, img, 1.0 - b_alpha, 0.0, dst=img)

        # Rising glowing energy rings inside the beam
        for r_idx in range(4):
            rp = (t * 0.55 + r_idx * 0.25) % 1.0
            ry = int(lerp(640.0, uy + 18.0, rp))
            rw = int(lerp(110.0, 24.0, rp))
            rh = max(4, int(rw * 0.22))
            ring_op = math.sin(math.pi * rp) * beam_strength * 0.65
            rc = (
                int(min(255, beam_col[0] * ring_op + 80 * ring_op)),
                int(min(255, beam_col[1] * ring_op + 80 * ring_op)),
                int(min(255, beam_col[2] * ring_op + 80 * ring_op)),
            )
            cv2.ellipse(img, (ux, ry), (rw, rh), 0, 0, 360, rc, 2, cv2.LINE_AA)

        # Rising honey/stardust motes in beam
        for m in assets["beam_motes"]:
            mp = (t * m["spd"] + m["ph"]) % 1.0
            my = int(lerp(644.0, uy + 16.0, mp))
            half_w = lerp(112.0, 22.0, mp)
            mx = int(ux + m["off"] * half_w + 10.0 * math.sin(mp * m["sw"] * math.pi + t * 2.0))
            fade = math.sin(math.pi * mp) * beam_strength
            mc = (int(120 * fade), int(232 * fade), int(255 * fade))
            cv2.circle(img, (mx, my), m["r"], mc, -1, cv2.LINE_AA)

        add_glow_patch(img, assets["beam_pool_glow"], ux, 646, intensity=0.55 * beam_strength + 0.25 * beat)

    # 2. UFO Glow Halo
    add_glow_patch(img, assets["ufo_glow"], ux, uy, intensity=(0.65 + 0.35 * beat) * ufo_presence)

    # 3. Glazed Doughnut Body (rotated slightly along flight path)
    deg = math.degrees(tilt)
    # Baked golden dough bottom ring
    cv2.ellipse(img, (ux, uy + 8), (82, 26), deg, 0, 360, (56, 138, 218), -1, cv2.LINE_AA)
    # Strawberry-tangerine glossy icing top
    cv2.ellipse(img, (ux, uy - 1), (80, 24), deg, 0, 360, (158, 72, 255), -1, cv2.LINE_AA)
    cv2.ellipse(img, (ux - 8, uy - 5), (62, 14), deg, 190, 350, (220, 175, 255), 3, cv2.LINE_AA)

    # Glowing central doughnut hole / reactor core!
    cv2.ellipse(img, (ux, uy - 2), (24, 9), deg, 0, 360, (68, 32, 84), -1, cv2.LINE_AA)
    core_col = lerp_bgr((140, 245, 255), (255, 220, 120), 0.5 + 0.5 * math.sin(t * 4.5))
    cv2.ellipse(img, (ux, uy), (16, 5), deg, 0, 360, core_col, -1, cv2.LINE_AA)

    # Rainbow neon sprinkles & chasing rim lights around the doughnut!
    sprinkle_cols = [(75, 255, 195), (45, 225, 255), (255, 235, 95), (255, 155, 245)]
    for k in range(10):
        ang = k * (tau / 10.0) + t * 0.55
        if math.sin(ang) > -0.6:
            px, py = rot_pt(ux + 54.0 * math.cos(ang), uy - 2.0 + 15.0 * math.sin(ang), ux, uy, tilt)
            col = sprinkle_cols[k % len(sprinkle_cols)]
            cv2.ellipse(img, (int(px), int(py)), (4, 2), math.degrees(ang), 0, 360, col, -1, cv2.LINE_AA)

    for k in range(8):
        ang = k * (tau / 8.0) - t * 2.2
        px, py = rot_pt(ux + 72.0 * math.cos(ang), uy + 6.0 + 19.0 * math.sin(ang), ux, uy, tilt)
        pulse = 0.5 + 0.5 * math.sin(t * BEAT_HZ * tau + k)
        lcol = (int(150 + 105 * pulse), int(220 + 35 * pulse), 255)
        cv2.circle(img, (int(px), int(py)), 3, lcol, -1, cv2.LINE_AA)


def draw_bigfoot(
    img, base_x: int, base_y: int, t: float, beat: float, sing_open: float,
    director: SaucerSceneDirector
):
    """Shaggy lovable Bigfoot: sips mango tea -> waves -> boogies & levitates in the tractor beam!"""
    tau = 2.0 * math.pi
    boogie_mix = smoothstep((t - (director.t_chorus1 - 1.2)) / 2.2)
    wave_mix = smoothstep((t - (director.t_sasquatch_wave - 0.8)) / 1.0) * (1.0 - smoothstep((t - (director.t_chorus1 + 1.5)) / 1.8))
    lev_mix = smoothstep((t - director.t_hop_in) / 3.0) * (1.0 - 0.4 * smoothstep((t - (director.t_outro + 10.0)) / 8.0))

    groove = math.sin(t * BEAT_HZ * math.pi)
    bounce = (2.5 + 6.5 * boogie_mix) * abs(math.sin(t * BEAT_HZ * tau * 0.5)) + 3.0 * beat
    sway = (3.5 + 14.0 * boogie_mix) * groove
    lev_y = -14.0 * lev_mix * (0.6 + 0.4 * math.sin(t * 2.2))

    # Ground shadow
    sh_scale = 1.0 - 0.22 * lev_mix
    cv2.ellipse(img, (int(base_x + sway * 0.3), base_y + 5), (int(44 * sh_scale), int(10 * sh_scale)), 0, 0, 360, (24, 34, 38), -1, cv2.LINE_AA)

    hip_x = base_x + sway * 0.7
    hip_y = base_y - 72.0 + bounce + lev_y
    lean = (0.04 + 0.08 * boogie_mix) * groove

    fur_base = (44, 62, 108)
    fur_hi = (66, 92, 146)
    fur_dark = (30, 42, 76)
    face_skin = (92, 122, 168)

    # Bigfoot's Big Feet & Shaggy Legs!
    step_l = -4.5 * boogie_mix * max(0.0, math.sin(t * BEAT_HZ * tau))
    step_r = -4.5 * boogie_mix * max(0.0, math.sin(t * BEAT_HZ * tau + math.pi))
    for fx_off, fy_off, side in [(-20, step_l, -1), (20, step_r, 1)]:
        fx = base_x + fx_off + sway * 0.2
        fy = base_y + fy_off + lev_y
        kx = (hip_x + fx_off * 0.6 + fx) * 0.5 + sway * 0.15
        ky = (hip_y + fy) * 0.5
        cv2.line(img, (int(hip_x + side * 12), int(hip_y)), (int(kx), int(ky)), fur_base, 22, cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(fx), int(fy - 4)), fur_base, 20, cv2.LINE_AA)
        cv2.ellipse(img, (int(fx + side * 5), int(fy)), (18, 8), 0, 0, 360, fur_dark, -1, cv2.LINE_AA)

    # Shaggy Torso
    torso = rot_pts([
        (hip_x - 32, hip_y + 10), (hip_x + 32, hip_y + 10),
        (hip_x + 36, hip_y - 68), (hip_x + 18, hip_y - 84),
        (hip_x - 18, hip_y - 84), (hip_x - 36, hip_y - 68),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [torso], fur_base, cv2.LINE_AA)
    # Lighter fuzzy belly patch
    belly = rot_pts([
        (hip_x - 19, hip_y + 4), (hip_x + 19, hip_y + 4),
        (hip_x + 21, hip_y - 46), (hip_x - 21, hip_y - 46),
    ], hip_x, hip_y, lean)
    cv2.fillPoly(img, [belly], fur_hi, cv2.LINE_AA)

    # Head & Giant Grin
    neck = rot_pt(hip_x, hip_y - 82, hip_x, hip_y, lean)
    hx, hy = int(round(neck[0])), int(round(neck[1] - 18))
    cv2.ellipse(img, (hx, hy), (23, 27), math.degrees(lean * 0.5), 0, 360, fur_base, -1, cv2.LINE_AA)
    # Conical Sasquatch crest tuft
    cv2.fillPoly(img, [np.array([[hx - 12, hy - 22], [hx, hy - 36], [hx + 12, hy - 22]], dtype=np.int32)], fur_hi, cv2.LINE_AA)
    # Face mask
    cv2.ellipse(img, (hx, hy - 2), (16, 12), 0, 0, 360, face_skin, -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 11), (14, 10), 0, 0, 360, face_skin, -1, cv2.LINE_AA)

    # Expressive Eyes
    cv2.circle(img, (hx - 6, hy - 4), 4, (245, 250, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 6, hy - 4), 4, (245, 250, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (hx - 6, hy - 4), 2, (24, 24, 30), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 6, hy - 4), 2, (24, 24, 30), -1, cv2.LINE_AA)

    # Giant Grin!
    grin_open = max(0.35, sing_open * 0.7 + 0.35 * boogie_mix)
    cv2.ellipse(img, (hx, hy + 11), (10, int(round(4 + 4 * grin_open))), 0, 0, 180, (44, 32, 72), -1, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy + 11), (9, 3), 0, 0, 180, (245, 248, 255), -1, cv2.LINE_AA)

    # Arms: Act 0 sips mango tea or waves; Chorus+ boogies!
    sh_l = rot_pt(hip_x - 32, hip_y - 68, hip_x, hip_y, lean)
    sh_r = rot_pt(hip_x + 32, hip_y - 68, hip_x, hip_y, lean)

    if boogie_mix < 0.5:
        sip = 0.5 + 0.5 * math.sin(t * 1.4)
        l_hand = (lerp(sh_l[0] - 12, hx - 10, sip * 0.7), lerp(sh_l[1] + 22, hy + 14, sip * 0.7))
        if wave_mix > 0.1:
            wv = 14.0 * math.sin(t * 7.5)
            r_hand = (sh_r[0] + 26 + wv, sh_r[1] - 32)
        else:
            r_hand = (sh_r[0] + 18, sh_r[1] + 26 + 6 * math.sin(t * 2.5))
    else:
        pump_l = math.sin(t * BEAT_HZ * tau)
        pump_r = math.sin(t * BEAT_HZ * tau + math.pi * 0.85)
        l_hand = (sh_l[0] - 24 + 10 * pump_l, sh_l[1] - 10 - 16 * abs(pump_l))
        r_hand = (sh_r[0] + 24 + 10 * pump_r, sh_r[1] - 10 - 16 * abs(pump_r))

    for sh, hd, side in [(sh_l, l_hand, -1), (sh_r, r_hand, 1)]:
        elb = ((sh[0] + hd[0]) * 0.5 + side * 12, (sh[1] + hd[1]) * 0.5 + 10)
        cv2.line(img, (int(sh[0]), int(sh[1])), (int(elb[0]), int(elb[1])), fur_base, 16, cv2.LINE_AA)
        cv2.line(img, (int(elb[0]), int(elb[1])), (int(hd[0]), int(hd[1])), fur_base, 14, cv2.LINE_AA)
        cv2.circle(img, (int(hd[0]), int(hd[1])), 7, face_skin, -1, cv2.LINE_AA)

    # Steaming Mango Tea Mug in left hand during Act 0!
    if boogie_mix < 0.7:
        mx, my = int(l_hand[0]), int(l_hand[1] - 4)
        cv2.rectangle(img, (mx - 7, my - 8), (mx + 7, my + 6), (48, 178, 255), -1)
        cv2.rectangle(img, (mx - 7, my - 8), (mx + 7, my + 6), (225, 245, 255), 1)
        for s_k in range(2):
            sp = (t * 0.9 + s_k * 0.5) % 1.0
            sx = mx + int(4 * math.sin(sp * 6.0 + t * 2.0))
            sy = my - 10 - int(18 * sp)
            cv2.circle(img, (sx, sy), 3, (235, 245, 255), -1, cv2.LINE_AA)


def draw_martians_in_velvet_shoes(img, base_y: int, t: float, beat: float, lev_mix: float):
    """Three adorable little green Martians wearing plush crimson/purple velvet shoes."""
    tau = 2.0 * math.pi
    positions = [(445, 0.0, (44, 34, 198)), (505, 1.1, (148, 36, 178)), (560, 2.2, (52, 42, 212))]
    for idx, (mx, ph, shoe_col) in enumerate(positions):
        hop = 6.0 * abs(math.sin(t * BEAT_HZ * tau * 0.5 + ph)) + 3.0 * beat
        sway = 5.0 * math.sin(t * BEAT_HZ * math.pi + ph)
        lev = -10.0 * lev_mix * (0.5 + 0.5 * math.sin(t * 2.5 + ph))
        cx = int(round(mx + sway))
        cy = int(round(base_y - hop + lev))

        cv2.ellipse(img, (cx, base_y + 3), (15, 4), 0, 0, 360, (24, 34, 36), -1, cv2.LINE_AA)

        # Plush Velvet Shoes with gold trim!
        for sx_off in (-7, 7):
            cv2.ellipse(img, (cx + sx_off, cy - 3), (7, 4), 0, 0, 360, shoe_col, -1, cv2.LINE_AA)
            cv2.circle(img, (cx + sx_off, cy - 5), 2, (55, 215, 255), -1, cv2.LINE_AA)

        # Little Lime Alien Body & Head
        cv2.ellipse(img, (cx, cy - 18), (11, 14), 0, 0, 360, (98, 224, 128), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy - 37), (14, 13), 0, 0, 360, (124, 245, 152), -1, cv2.LINE_AA)

        # Bobbing Antenna
        ant_x = cx + int(4 * math.sin(t * 5.0 + ph))
        cv2.line(img, (cx, cy - 49), (ant_x, cy - 61), (112, 232, 138), 2, cv2.LINE_AA)
        cv2.circle(img, (ant_x, cy - 62), 3, (58, 235, 255), -1, cv2.LINE_AA)

        # 3 Shiny Eyes & Ear-to-Ear Smile!
        for ex, ey in [(cx - 6, cy - 38), (cx + 6, cy - 38), (cx, cy - 44)]:
            cv2.circle(img, (ex, ey), 3, (25, 28, 32), -1, cv2.LINE_AA)
            cv2.circle(img, (ex - 1, ey - 1), 1, (255, 255, 255), -1)
        cv2.ellipse(img, (cx, cy - 32), (8, 4), 0, 0, 180, (28, 52, 42), 2, cv2.LINE_AA)

        # Grooving Arms (middle Martian reaches toward vinyl turntable!)
        wave = 6.0 * math.sin(t * BEAT_HZ * tau + ph)
        if idx == 1:
            cv2.line(img, (cx - 10, cy - 22), (cx - 16, cy - 36), (112, 232, 138), 4, cv2.LINE_AA)
            cv2.line(img, (cx + 10, cy - 22), (cx + 18, cy - 34 + int(wave)), (112, 232, 138), 4, cv2.LINE_AA)
        else:
            cv2.line(img, (cx - 10, cy - 22), (cx - 18, cy - 28 + int(wave)), (112, 232, 138), 4, cv2.LINE_AA)
            cv2.line(img, (cx + 10, cy - 22), (cx + 18, cy - 28 - int(wave)), (112, 232, 138), 4, cv2.LINE_AA)

        # Floating Blues / Cosmic Music Notes
        np_p = (t * 0.45 + ph * 0.3) % 1.0
        nx = cx + int(10 * math.sin(np_p * 5.0))
        ny = cy - 68 - int(np_p * 42)
        op = math.sin(math.pi * np_p)
        if op > 0.15:
            col = (int(255 * op), int(210 * op), int(115 * op))
            cv2.circle(img, (nx, ny), 3, col, -1, cv2.LINE_AA)
            cv2.line(img, (nx + 2, ny), (nx + 2, ny - 10), col, 2, cv2.LINE_AA)
            cv2.line(img, (nx + 2, ny - 10), (nx + 7, ny - 8), col, 2, cv2.LINE_AA)


def draw_nessie_in_bay(img, cx: int, water_y: int, t: float, beat: float, height_frac: float, hooray: float):
    """Loch Ness Nessie in the bay wearing cool sunglasses & yelling Hooray!"""
    # Concentric bay splash rings
    for k in range(3):
        rp = (t * 0.8 + k * 0.33) % 1.0
        rw = int(28 + rp * 48)
        fade = (1.0 - rp) * (0.45 + 0.55 * height_frac)
        col = (int(180 * fade + 40), int(215 * fade + 30), int(230 * fade + 30))
        cv2.ellipse(img, (cx, water_y + 4), (rw, max(4, int(rw * 0.22))), 0, 0, 360, col, 2, cv2.LINE_AA)

    if height_frac <= 0.10:
        return

    rise = height_frac * (76.0 + 6.0 * abs(math.sin(t * BEAT_HZ * math.pi)))
    sway = 10.0 * math.sin(t * BEAT_HZ * math.pi)
    neck_col = (128, 178, 52)
    belly_col = (165, 224, 118)

    # S-curve serpentine neck rising cleanly from water_y
    pts = []
    for k in range(10):
        f = k / 9.0
        nx = cx + sway * f - 14.0 * math.sin(f * math.pi)
        ny = water_y + 6 - rise * f
        pts.append([nx, ny])

    for k in range(len(pts) - 1):
        p1 = (int(pts[k][0]), int(pts[k][1]))
        p2 = (int(pts[k + 1][0]), int(pts[k + 1][1]))
        th = int(lerp(20, 14, k / 8.0))
        cv2.line(img, p1, p2, neck_col, th, cv2.LINE_AA)
        cv2.line(img, (p1[0] + 3, p1[1]), (p2[0] + 3, p2[1]), belly_col, max(4, th // 3), cv2.LINE_AA)

    # Head + cute snout facing left toward the party!
    hx, hy = int(round(pts[-1][0])), int(round(pts[-1][1]))
    cv2.ellipse(img, (hx - 8, hy), (18, 12), -6, 0, 360, neck_col, -1, cv2.LINE_AA)
    # Cute head crests
    cv2.circle(img, (hx + 4, hy - 11), 4, (58, 212, 198), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 10, hy - 6), 3, (58, 212, 198), -1, cv2.LINE_AA)

    # Cool Retro Sunglasses!
    cv2.rectangle(img, (hx - 21, hy - 7), (hx - 10, hy + 1), (22, 22, 28), -1)
    cv2.rectangle(img, (hx - 8, hy - 7), (hx + 3, hy + 1), (22, 22, 28), -1)
    cv2.rectangle(img, (hx - 21, hy - 7), (hx - 10, hy + 1), (240, 145, 255), 2)
    cv2.rectangle(img, (hx - 8, hy - 7), (hx + 3, hy + 1), (240, 145, 255), 2)
    cv2.line(img, (hx - 10, hy - 4), (hx - 8, hy - 4), (240, 145, 255), 2)
    cv2.line(img, (hx + 3, hy - 4), (hx + 8, hy - 2), (240, 145, 255), 2)

    # Mouth (opens wide when yelling "Hooray!")
    if hooray > 0.2:
        cv2.ellipse(img, (hx - 15, hy + 6), (7, int(3 + 4 * hooray)), 0, 0, 360, (48, 34, 88), -1, cv2.LINE_AA)
    else:
        cv2.line(img, (hx - 22, hy + 5), (hx - 8, hy + 6), (34, 58, 44), 2, cv2.LINE_AA)

    # Secondary Loch Ness water hump behind her
    if height_frac > 0.45:
        hump_x = cx + 48
        cv2.ellipse(img, (hump_x, water_y + 4), (22, 12), 0, 180, 360, neck_col, -1, cv2.LINE_AA)
        cv2.ellipse(img, (hump_x, water_y + 6), (26, 5), 0, 0, 360, (190, 225, 238), 1, cv2.LINE_AA)


def draw_mothman_with_banjo(img, cx: int, base_y: int, t: float, beat: float, director: SaucerSceneDirector):
    """Fuzzy Mothman fluttering by the lemon stand strumming a cosmic star-banjo."""
    tau = 2.0 * math.pi
    arrive = smoothstep((t - (director.t_mothman - 2.0)) / 2.2)
    float_extra = smoothstep((t - director.t_outro) / 4.0)
    # Flies gently in from upper-left before Verse 2, hovers steadily
    px = int(lerp(cx - 110, cx, arrive) + 8.0 * math.sin(t * 1.4))
    py = int(lerp(base_y - 120, base_y, arrive) - 18.0 * float_extra + 9.0 * math.sin(t * 2.6) - 4.0 * beat)

    flap = math.sin(t * 11.5)
    wing_w = int(round(44 - 14 * abs(flap)))
    wing_y = int(round(-14 * flap))

    # Feathered Velvet Moth Wings
    for side in (-1, 1):
        wpts = np.array([
            [px, py - 24],
            [px + side * wing_w, py - 44 + wing_y],
            [px + side * (wing_w + 8), py - 12 + wing_y // 2],
            [px + side * int(wing_w * 0.7), py + 10],
            [px, py],
        ], dtype=np.int32)
        cv2.fillPoly(img, [wpts], (54, 42, 68), cv2.LINE_AA)
        cv2.polylines(img, [wpts], True, (118, 86, 148), 2, cv2.LINE_AA)
        # Cosmic wing eye-spots
        cv2.circle(img, (px + side * int(wing_w * 0.55), py - 20 + wing_y // 2), 5, (185, 125, 255), -1, cv2.LINE_AA)

    # Fuzzy Body & Head
    cv2.ellipse(img, (px, py - 12), (14, 22), 0, 0, 360, (44, 38, 52), -1, cv2.LINE_AA)
    cv2.circle(img, (px, py - 38), 12, (44, 38, 52), -1, cv2.LINE_AA)
    # Feathered Moth Antennae
    cv2.line(img, (px - 5, py - 48), (px - 15, py - 62), (96, 82, 122), 2, cv2.LINE_AA)
    cv2.line(img, (px + 5, py - 48), (px + 15, py - 62), (96, 82, 122), 2, cv2.LINE_AA)
    # Glowing Ruby Mothman Eyes!
    cv2.circle(img, (px - 5, py - 39), 4, (55, 48, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (px + 5, py - 39), 4, (55, 48, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (px - 5, py - 39), 2, (165, 185, 255), -1)
    cv2.circle(img, (px + 5, py - 39), 2, (165, 185, 255), -1)

    # Cosmic Star-Banjo!
    cv2.line(img, (px + 4, py - 14), (px - 22, py - 28), (112, 225, 255), 4, cv2.LINE_AA)
    cv2.circle(img, (px + 8, py - 10), 12, (238, 175, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (px + 8, py - 10), 9, (112, 240, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (px + 8, py - 10), 4, (44, 38, 52), -1, cv2.LINE_AA)
    strum = int(5.0 * math.sin(t * BEAT_HZ * tau * 2.0))
    cv2.line(img, (px + 12, py - 18), (px + 7, py - 10 + strum), (68, 62, 82), 4, cv2.LINE_AA)


def draw_chupacabra(img, cx: int, base_y: int, t: float, beat: float):
    """Cool spiky teal Chupacabra holding lemonade, dancing softly in the purple shade."""
    tau = 2.0 * math.pi
    sway = 7.5 * math.sin(t * BEAT_HZ * math.pi * 0.5)
    bob = 3.5 * abs(math.sin(t * BEAT_HZ * tau * 0.5))
    bx = int(round(cx + sway))
    by = int(round(base_y - bob))

    cv2.ellipse(img, (bx, base_y + 3), (20, 5), 0, 0, 360, (24, 30, 36), -1, cv2.LINE_AA)
    skin = (134, 178, 72)
    spine_col = (195, 92, 232)

    # Legs
    cv2.line(img, (bx - 7, by - 20), (bx - 10, by), skin, 7, cv2.LINE_AA)
    cv2.line(img, (bx + 7, by - 20), (bx + 10, by), skin, 7, cv2.LINE_AA)

    # Body & Dorsal Spines
    cv2.ellipse(img, (bx, by - 34), (13, 18), 0, 0, 360, skin, -1, cv2.LINE_AA)
    for sy_off in (-46, -38, -30):
        cv2.fillPoly(img, [np.array([[bx - 12, by + sy_off], [bx - 21, by + sy_off - 3], [bx - 11, by + sy_off + 5]], dtype=np.int32)], spine_col, cv2.LINE_AA)

    # Head + Pointed Ears + Friendly Fangs
    hx, hy = bx + 2, by - 58
    cv2.fillPoly(img, [np.array([[hx - 8, hy - 6], [hx - 15, hy - 22], [hx - 2, hy - 11]], dtype=np.int32)], skin, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[hx + 4, hy - 6], [hx + 14, hy - 22], [hx + 9, hy - 6]], dtype=np.int32)], skin, cv2.LINE_AA)
    cv2.ellipse(img, (hx, hy), (13, 11), 0, 0, 360, skin, -1, cv2.LINE_AA)
    cv2.circle(img, (hx - 4, hy - 2), 3, (52, 235, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (hx + 5, hy - 2), 3, (52, 235, 255), -1, cv2.LINE_AA)
    cv2.line(img, (hx - 4, hy + 5), (hx + 6, hy + 5), (26, 42, 34), 2, cv2.LINE_AA)
    cv2.circle(img, (hx - 1, hy + 6), 1, (255, 255, 255), -1)
    cv2.circle(img, (hx + 4, hy + 6), 1, (255, 255, 255), -1)

    # Arm holding frosty Lemonade cup!
    lx, ly = bx + 18, by - 36 + int(3 * math.sin(t * 3.0))
    cv2.line(img, (bx + 9, by - 42), (lx, ly), skin, 5, cv2.LINE_AA)
    cv2.rectangle(img, (lx - 5, ly - 10), (lx + 5, ly + 2), (82, 238, 255), -1)
    cv2.line(img, (lx + 1, ly - 10), (lx + 4, ly - 16), (145, 78, 255), 2, cv2.LINE_AA)


def draw_yeti_on_mushroom(img, cx: int, seat_y: int, t: float, beat: float, sing_open: float):
    """Fluffy snow-white Yeti laughing on the mushroom seat & tapping his fuzzy feet!"""
    tau = 2.0 * math.pi
    bounce = 3.5 * abs(math.sin(t * BEAT_HZ * tau * 0.5)) + 2.5 * beat
    by = int(round(seat_y - bounce))

    fur = (242, 240, 228)
    fur_sh = (212, 206, 184)
    face = (204, 168, 128)

    # Tapping fuzzy Yeti feet!
    tap_l = -7.0 * max(0.0, math.sin(t * BEAT_HZ * tau))
    tap_r = -7.0 * max(0.0, math.sin(t * BEAT_HZ * tau + math.pi))
    for fx_off, fy_off in [(-16, tap_l), (16, tap_r)]:
        cv2.line(img, (cx + fx_off // 2, by - 4), (cx + fx_off, int(seat_y + 18 + fy_off)), fur_sh, 11, cv2.LINE_AA)
        cv2.ellipse(img, (cx + fx_off, int(seat_y + 22 + fy_off)), (12, 6), 0, 0, 360, fur, -1, cv2.LINE_AA)

    # Round fluffy torso & head
    cv2.ellipse(img, (cx, by - 26), (26, 26), 0, 0, 360, fur, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, by - 56), (20, 19), 0, 0, 360, fur, -1, cv2.LINE_AA)
    # Cute little Yeti horns
    cv2.fillPoly(img, [np.array([[cx - 15, by - 68], [cx - 22, by - 80], [cx - 8, by - 72]], dtype=np.int32)], (168, 224, 248), cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[cx + 15, by - 68], [cx + 22, by - 80], [cx + 8, by - 72]], dtype=np.int32)], (168, 224, 248), cv2.LINE_AA)

    # Ice-blue face & laughing mouth
    cv2.ellipse(img, (cx, by - 54), (13, 11), 0, 0, 360, face, -1, cv2.LINE_AA)
    cv2.circle(img, (cx - 5, by - 57), 2, (28, 32, 42), -1, cv2.LINE_AA)
    cv2.circle(img, (cx + 5, by - 57), 2, (28, 32, 42), -1, cv2.LINE_AA)
    laugh_h = int(round(3 + 4 * max(0.35, sing_open)))
    cv2.ellipse(img, (cx, by - 49), (7, laugh_h), 0, 0, 180, (48, 38, 86), -1, cv2.LINE_AA)

    # Slapping knees / waving arms
    slap = 5.0 * math.sin(t * BEAT_HZ * tau)
    cv2.line(img, (cx - 22, by - 34), (cx - 24, by - 12 + int(slap)), fur_sh, 10, cv2.LINE_AA)
    cv2.line(img, (cx + 22, by - 34), (cx + 24, by - 12 - int(slap)), fur_sh, 10, cv2.LINE_AA)


# ==============================================================================
# 5. PER-FRAME EVOLVING WORLD RENDERER
# ==============================================================================
def render_saucer_frame(t: float, assets: Dict[str, Any], beat: float, sing_open: float) -> np.ndarray:
    director: SaucerSceneDirector = assets["director"]
    darkness, lavender_haze, aurora_amt, dawn_amt = director.sky_phase(t)

    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # 1. Evolving 5-Act Sky Gradient (BGR)
    # Keyframes: Sunset (0.0) -> Twilight (0.5) -> Night (1.0) + Lavender Haze + Golden Dawn
    top_sun = (145.0, 96.0, 215.0)
    mid_sun = (122.0, 152.0, 252.0)
    hor_sun = (96.0, 198.0, 255.0)

    top_ngt = (64.0, 24.0, 38.0)
    mid_ngt = (118.0, 46.0, 92.0)
    hor_ngt = (138.0, 74.0, 168.0)

    top_col = np.array(lerp_bgr(top_sun, top_ngt, darkness), dtype=np.float32)
    mid_col = np.array(lerp_bgr(mid_sun, mid_ngt, darkness), dtype=np.float32)
    hor_col = np.array(lerp_bgr(hor_sun, hor_ngt, darkness), dtype=np.float32)

    if lavender_haze > 0.02:
        lav_mid = np.array([218.0, 118.0, 185.0], dtype=np.float32)
        mid_col = mid_col * (1.0 - 0.55 * lavender_haze) + lav_mid * (0.55 * lavender_haze)

    if dawn_amt > 0.02:
        dawn_hor = np.array([128.0, 214.0, 255.0], dtype=np.float32)
        hor_col = hor_col * (1.0 - 0.7 * dawn_amt) + dawn_hor * (0.7 * dawn_amt)

    t_arr = np.linspace(0.0, 1.0, SKY_H, dtype=np.float32)[:, None]
    rows = np.zeros((SKY_H, 1, 3), dtype=np.float32)
    up = (t_arr < 0.54).flatten()
    tu = t_arr[up] / 0.54
    tl = (t_arr[~up] - 0.54) / 0.46
    rows[up, 0, :] = top_col * (1.0 - tu) + mid_col * tu
    rows[~up, 0, :] = mid_col * (1.0 - tl) + hor_col * tl
    sky_bgr = np.repeat(rows, WIDTH, axis=1)

    # 2. Vectorized Psychedelic Liquid Light Show Ribbons (computed at 320x123!)
    if aurora_amt > 0.02 or lavender_haze > 0.02:
        gx_n, gy_n = assets["gx_n"], assets["gy_n"]
        wave1 = np.sin(gx_n * 8.0 + t * 0.45 + 1.4 * np.sin(gy_n * 5.0 - t * 0.35))
        wave2 = np.cos(gx_n * 5.5 - t * 0.32 + gy_n * 6.5)
        rib = np.clip((wave1 * wave2 + 0.35) * 0.85, 0.0, 1.0) * np.exp(-((gy_n - 0.42) ** 2) / 0.14)
        plasma_small = np.stack([
            rib * (215.0 + 40.0 * lavender_haze),
            rib * (110.0 + 85.0 * math.sin(t * 0.25) ** 2),
            rib * (185.0 + 65.0 * (0.5 + 0.5 * math.cos(t * 0.3))),
        ], axis=-1).astype(np.uint8)
        plasma_full = cv2.resize(plasma_small, (WIDTH, SKY_H), interpolation=cv2.INTER_LINEAR)
        strength = 0.26 * aurora_amt + 0.22 * lavender_haze + 0.10 * beat
        sky_bgr = np.clip(sky_bgr + plasma_full.astype(np.float32) * strength, 0, 255)

    frame[:SKY_H] = sky_bgr.astype(np.uint8)

    # 3. Setting Mango Sun (Acts 0-1) & Rising Crescent Moon (Acts 2-4)
    sun_y = int(round(195.0 + 255.0 * smoothstep(darkness)))
    if sun_y < SKY_H + 40:
        sun_vis = max(0.0, 1.0 - darkness * 1.1)
        if sun_vis > 0.03:
            add_glow_patch(frame, assets["sun_glow"], 240, sun_y, intensity=0.65 * sun_vis)
            cv2.circle(frame, (240, sun_y), 32, (125, 224, 255), -1, cv2.LINE_AA)

    moon_vis = smoothstep((darkness - 0.35) / 0.55)
    if moon_vis > 0.03:
        mx, my = 1095, int(round(295 - 165 * moon_vis))
        cv2.circle(frame, (mx, my), 26, (238, 244, 252), -1, cv2.LINE_AA)
        # Carve crescent using sampled sky color near (mx, my)
        sky_bg = tuple(int(c) for c in frame[max(0, my), min(WIDTH - 1, mx + 28)])
        cv2.circle(frame, (mx + 10, my - 5), 22, sky_bg, -1, cv2.LINE_AA)

    # 4. Twinkling Stars & Shooting Stars
    if darkness > 0.15:
        star_op = smoothstep((darkness - 0.15) / 0.65)
        for sx, sy, sr, ph in assets["stars"]:
            tw = 0.55 + 0.45 * math.sin(t * 3.8 + ph)
            val = int(round(255 * star_op * tw))
            if val > 40:
                cv2.circle(frame, (sx, sy), sr, (val, val - 10, val), -1, cv2.LINE_AA)

        for prog, sx0, sy0 in director.shooting_stars(t):
            hx = sx0 - 330.0 * prog
            hy = sy0 + 130.0 * prog
            tx = hx + 72.0
            ty = hy - 28.0
            op = math.sin(math.pi * prog)
            col = (int(225 * op), int(240 * op), int(255 * op))
            cv2.line(frame, (int(hx), int(hy)), (int(tx), int(ty)), col, 2, cv2.LINE_AA)
            cv2.circle(frame, (int(hx), int(hy)), 3, (255, 255, 255), -1, cv2.LINE_AA)

    # 5. Distant Desert Mesas & Rolling Hills (dynamically tinted with time-of-day)
    mesa_col = lerp_bgr((98, 72, 132), (56, 36, 74), darkness)
    hill_col = lerp_bgr((76, 68, 108), (44, 34, 62), darkness)
    frame[:SKY_H][assets["mesa_mask"] > 0] = mesa_col
    frame[:SKY_H][assets["hill_mask"] > 0] = hill_col

    # 6. Shining Bay Cove (y = 460..585, right side x = 860..1280)
    water_top, water_bot = 460, 595
    bay_base = lerp_bgr((112, 92, 74), (72, 46, 42), darkness)
    frame[water_top:water_bot, 840:WIDTH] = bay_base
    # Animated horizontal wave glints & moon/UFO reflection
    shimmer_col = lerp_bgr((132, 205, 248), (225, 195, 215), darkness)
    for wy in range(water_top + 6, water_bot - 6, 7):
        w_off = int(18.0 * math.sin(t * 2.2 + wy * 0.25))
        for wx_base in (920, 1025, 1135, 1220):
            wx1 = max(865, wx_base + w_off)
            wx2 = min(WIDTH - 5, wx1 + 36 + (wy % 17))
            cv2.line(frame, (wx1, wy), (wx2, wy), shimmer_col, 1, cv2.LINE_AA)

    # Nessie pops out of the Shining Bay!
    nessie_h = director.nessie_height(t)
    hooray = director.hooray_boost(t)
    draw_nessie_in_bay(frame, 1140, 526, t, beat=beat, height_frac=nessie_h, hooray=hooray)

    # 7. Backyard Cosmic Lawn (overlays the left & shoreline edge cleanly)
    lawn_y0 = assets["lawn_y0"]
    lawn_col = lerp_bgr((48, 108, 66), (44, 66, 48), darkness)
    if lavender_haze > 0.1:
        lawn_col = lerp_bgr(lawn_col, (62, 62, 76), lavender_haze * 0.4)
    frame[lawn_y0:HEIGHT][assets["lawn_mask"] > 0] = lawn_col

    # Subtle curved darker lawn path/depth band
    cv2.ellipse(frame, (640, 705), (610, 88), 0, 180, 360, lerp_bgr((38, 86, 54), (36, 50, 38), darkness), -1, cv2.LINE_AA)

    # 8. Glowing Doughnut UFO + Tractor Beam (behind foreground heads, above mesas)
    ufo_pres = director.ufo_presence(t)
    beam_str = director.beam_strength(t)
    draw_doughnut_ufo(frame, t, beat=beat, ufo_presence=ufo_pres, beam_strength=beam_str, director=director, assets=assets)

    # 9. Flying Saucer Tree (Left) + Bioluminescent Lawn Mushrooms
    draw_flying_saucer_tree(frame, 118, 595, t, beat=beat, darkness=darkness)
    for mx, my, mcol in [(205, 640, (245, 145, 255)), (810, 610, (125, 255, 185)), (862, 650, (115, 225, 255))]:
        if darkness > 0.18:
            add_glow_patch(frame, assets["mush_glow"], mx, my - 10, intensity=0.35 * darkness + 0.25 * beat)
        cv2.rectangle(frame, (mx - 3, my - 10), (mx + 3, my), (218, 232, 242), -1)
        cv2.ellipse(img=frame, center=(mx, my - 10), axes=(12, 7), angle=0, startAngle=180, endAngle=360, color=mcol, thickness=-1, lineType=cv2.LINE_AA)

    # 10. Lemonade Stand, Mothman, Chupacabra, Turntable, 3 Martians, Bigfoot, Yeti!
    draw_lemonade_stand(frame, 322, 578, t, beat=beat, glow_patch=assets["stand_glow"], darkness=darkness)
    draw_mothman_with_banjo(frame, 238, 512, t, beat=beat, director=director)
    draw_chupacabra(frame, 386, 592, t, beat=beat)

    draw_turntable_stump(frame, 504, 616, t, beat=beat)
    lev_mix = smoothstep((t - director.t_hop_in) / 3.0) * (1.0 - 0.4 * smoothstep((t - (director.t_outro + 10.0)) / 8.0))
    draw_martians_in_velvet_shoes(frame, 652, t, beat=beat, lev_mix=lev_mix)

    draw_bigfoot(frame, 695, 646, t, beat=beat, sing_open=sing_open, director=director)

    draw_mushroom_seat(frame, 976, 652, t, beat=beat, glow_patch=assets["mush_glow"], darkness=darkness)
    draw_yeti_on_mushroom(frame, 976, 618, t, beat=beat, sing_open=sing_open)

    # 11. Floating Honey/Firefly Stardust Particles across the lawn
    for ff in assets["fireflies"]:
        fx = int(round(ff["x0"] + ff["ax"] * math.sin(t * ff["fx"] + ff["ph"])))
        fy = int(round(ff["y0"] + ff["ay"] * math.cos(t * ff["fy"] + ff["ph"])))
        tw = 0.45 + 0.55 * math.sin(t * 4.2 + ff["ph"])
        if 0 <= fx < WIDTH and 340 <= fy < HEIGHT - 4:
            col = (int(ff["col"][0] * tw), int(ff["col"][1] * tw), int(ff["col"][2] * tw))
            cv2.circle(frame, (fx, fy), 2, col, -1, cv2.LINE_AA)

    # 12. Subtle Stoner-Psych Fuzz Pocket Beat Zoom on strong hits
    if beat > 0.78:
        zoom = 1.0 + 0.012 * (beat - 0.78) / 0.22
        M = cv2.getRotationMatrix2D((WIDTH * 0.5, HEIGHT * 0.5), 0, zoom)
        frame = cv2.warpAffine(frame, M, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT)

    return frame


# ==============================================================================
# 6. 67-FONT PER-WORD PSYCHEDELIC LYRIC CHOREOGRAPHER
# ==============================================================================
@dataclass
class WordSlot:
    word_dict: Dict[str, Any]
    cx: int
    cy: int
    font_name: str
    font_size: int
    shader_active: str
    glow_color: str
    is_punch: bool


@dataclass
class LaidOutLine:
    line_idx: int
    start: float
    end: float
    vis_start: float
    vis_end: float
    is_chorus: bool
    rows: List[List[WordSlot]]


CHORUS_SUBSTRINGS = (
    "whoa-oh",
    "dancing on the lawn",
    "bigfoot's boogieing",
    "sweeter than a tangerine",
    "aliens smiling",
    "cryptid party",
    "shine on, sweet saucer",
)

# Thematic word -> font pool mapping (ensures every word matches the song's exact personality!)
WORD_POOL_MAP = {
    "bigfoot": "cryptid_monster", "bigfoot's": "cryptid_monster", "sasquatch": "cryptid_monster",
    "nessie": "cryptid_monster", "nessie's": "cryptid_monster", "loch": "cryptid_monster",
    "ness": "cryptid_monster", "mothman": "cryptid_monster", "mothman's": "cryptid_monster",
    "chupacabra": "cryptid_monster", "yeti": "cryptid_monster", "yeti's": "cryptid_monster",
    "cryptid": "cryptid_monster",
    "saucer": "cosmic_scifi", "flying": "cosmic_scifi", "beam": "cosmic_scifi",
    "tractor": "cosmic_scifi", "aliens": "cosmic_scifi", "martians": "cosmic_scifi",
    "cosmic": "cosmic_scifi", "sky": "cosmic_scifi", "starry-eyed": "cosmic_scifi",
    "silver": "cosmic_scifi", "light": "cosmic_scifi",
    "tangerine": "groovy_bubble", "doughnut": "groovy_bubble", "glowing": "groovy_bubble",
    "mushroom": "groovy_bubble", "party": "groovy_bubble", "shine": "groovy_bubble",
    "fuzzy": "fuzzy_chunky", "boogieing": "fuzzy_chunky", "dancing": "fuzzy_chunky",
    "jamming": "fuzzy_chunky", "grin": "fuzzy_chunky", "giant": "fuzzy_chunky",
    "hooray": "fuzzy_chunky", "whoa-oh": "fuzzy_chunky", "alright": "fuzzy_chunky",
    "velvet": "retro_psychedelic", "vinyl": "retro_psychedelic", "blues": "retro_psychedelic",
    "shoes": "retro_psychedelic", "sunglasses": "retro_psychedelic", "spinning": "retro_psychedelic",
    "banjo": "desert_folk", "tree": "desert_folk", "lemon": "desert_folk",
    "stand": "desert_folk", "lemonade": "desert_folk", "tea": "desert_folk",
    "mango": "sweet_script", "sweeter": "sweet_script", "lavender": "sweet_script",
    "haze": "sweet_script", "honey": "sweet_script", "dreaming": "sweet_script",
    "dream": "sweet_script", "floating": "sweet_script", "softly": "sweet_script",
    "sweet": "sweet_script", "smiling": "sweet_script",
}

CONNECTOR_POOLS = ["fuzzy_chunky", "retro_psychedelic", "groovy_bubble", "desert_folk", "sweet_script"]

WORD_SHADER_MAP = {
    "tangerine": ("tangerine_dream", "tangerine"),
    "mango": ("tangerine_dream", "mango"),
    "sweeter": ("tangerine_dream", "tangerine"),
    "honey": ("honey_gold", "gold"),
    "shine": ("honey_gold", "gold"),
    "dawn": ("honey_gold", "tangerine"),
    "lemon": ("honey_gold", "gold"),
    "lemonade": ("honey_gold", "gold"),
    "lavender": ("lavender_haze", "lavender"),
    "haze": ("lavender_haze", "orchid"),
    "purple": ("lavender_haze", "orchid"),
    "dreaming": ("lavender_haze", "lavender"),
    "dream": ("lavender_haze", "lavender"),
    "martians": ("martian_lime", "martian_lime"),
    "aliens": ("martian_lime", "martian_lime"),
    "chupacabra": ("martian_lime", "martian_lime"),
    "nessie": ("martian_lime", "cyber_cyan"),
    "nessie's": ("martian_lime", "cyber_cyan"),
    "blues": ("blues_indigo", "blues_ice"),
    "vinyl": ("blues_indigo", "cyber_cyan"),
    "silver": ("silver_moon", "cyber_cyan"),
    "yeti": ("silver_moon", "blues_ice"),
    "yeti's": ("silver_moon", "blues_ice"),
    "saucer": ("cosmic_rainbow", "hot_pink"),
    "cosmic": ("cosmic_rainbow", "orchid"),
    "beam": ("fire_fuzz", "tangerine"),
    "tractor": ("fire_fuzz", "tangerine"),
    "boogieing": ("cosmic_rainbow", "tangerine"),
    "cryptid": ("cosmic_rainbow", "martian_lime"),
    "party": ("cosmic_rainbow", "hot_pink"),
    "bigfoot": ("fire_fuzz", "tangerine"),
    "bigfoot's": ("fire_fuzz", "tangerine"),
    "sasquatch": ("fire_fuzz", "mango"),
    "mothman": ("lavender_haze", "hot_pink"),
    "mothman's": ("lavender_haze", "hot_pink"),
    "hooray": ("cosmic_rainbow", "gold"),
}

PUNCH_WORDS = set(WORD_SHADER_MAP.keys()) | {
    "whoa-oh", "dancing", "lawn", "glowing", "doughnut", "floating", "jamming", "banjo",
    "velvet", "shoes", "sunglasses", "mushroom", "starry-eyed", "alright", "tonight",
}


class SaucerLyricChoreographer:
    """Assigns a unique curated Google Font & shader to every word with cap-height normalization."""

    def __init__(self, aligned_result: Dict[str, Any], font_manager: FontManager):
        self.fm = font_manager
        self.glyphs = GlyphRenderer(font_manager)
        self.lines_raw = aligned_result.get("lines", [])
        self.total_dur = max(1.0, float(aligned_result.get("metadata", {}).get("total_duration", 60.0)))
        self.singing_start = float(aligned_result.get("metadata", {}).get("singing_start", 5.0))
        self._ag_ratio_cache: Dict[str, float] = {}
        self.laid_out: List[LaidOutLine] = self._layout_all_lines()

    def _font_norm_ratio(self, font_name: str) -> float:
        if font_name not in self._ag_ratio_cache:
            _, ref_h = self.glyphs.measure_text("Ag", font_name, 56)
            # Normalize every font's visual height to ~48px at base size 52
            self._ag_ratio_cache[font_name] = max(0.62, min(1.36, 48.0 / max(18.0, float(ref_h))))
        return self._ag_ratio_cache[font_name]

    @staticmethod
    def _pick_word_font(w_clean: str, line_idx: int, word_idx: int, prev_font: Optional[str]) -> str:
        pool_name = WORD_POOL_MAP.get(w_clean)
        if pool_name is None:
            pool_name = CONNECTOR_POOLS[(line_idx * 3 + word_idx * 5 + len(w_clean)) % len(CONNECTOR_POOLS)]
        pool = FONT_POOLS[pool_name]
        seed = line_idx * 11 + word_idx * 17 + sum(ord(c) for c in w_clean)
        cand = pool[seed % len(pool)]
        if cand == prev_font and len(pool) > 1:
            cand = pool[(seed + 1) % len(pool)]
        return cand

    @staticmethod
    def _pick_word_shader(w_clean: str, is_chorus: bool, line_idx: int, word_idx: int) -> Tuple[str, str]:
        if w_clean in WORD_SHADER_MAP:
            return WORD_SHADER_MAP[w_clean]
        if is_chorus:
            cycle = [
                ("tangerine_dream", "tangerine"),
                ("lavender_haze", "lavender"),
                ("honey_gold", "gold"),
                ("martian_lime", "martian_lime"),
            ]
            return cycle[(line_idx + word_idx) % len(cycle)]
        cycle = [
            ("honey_gold", "gold"),
            ("tangerine_dream", "tangerine"),
            ("lavender_haze", "orchid"),
            ("blues_indigo", "cyber_cyan"),
        ]
        return cycle[(line_idx + word_idx) % len(cycle)]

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
        max_row_w = WIDTH - 140

        for line_idx, line in enumerate(self.lines_raw):
            words = line["words"]
            txt_l = line["text"].lower()
            is_chorus = any(sub in txt_l for sub in CHORUS_SUBSTRINGS)

            # 1. Assign unique font + shader + normalized size to EVERY word
            word_specs = []
            prev_font: Optional[str] = None
            base_sz = 53 if is_chorus else 48
            for w_idx, w_dict in enumerate(words):
                w_txt = w_dict["word"]
                w_clean = re.sub(r"[^a-z0-9'-]+", "", w_txt.lower())
                is_punch = w_clean in PUNCH_WORDS
                fname = self._pick_word_font(w_clean, line_idx, w_idx, prev_font)
                prev_font = fname
                shader, glow_c = self._pick_word_shader(w_clean, is_chorus, line_idx, w_idx)

                norm_r = self._font_norm_ratio(fname)
                pop_mul = 1.15 if is_punch else 0.96
                wsz = max(30, min(74, int(round(base_sz * norm_r * pop_mul))))
                word_specs.append([w_dict, fname, wsz, shader, glow_c, is_punch])

            # 2. Decide 1 row vs 2 balanced rows
            space_w = 22
            widths_1 = [self.glyphs.measure_text(sp[0]["word"], sp[1], sp[2])[0] for sp in word_specs]
            total_1 = sum(widths_1) + space_w * max(0, len(word_specs) - 1)

            if total_1 <= max_row_w and not (is_chorus and "," in line["text"] and len(words) >= 6):
                row_groups = [word_specs]
            else:
                split_w = self._split_words_smart(words) if len(words) > 2 else [words]
                if len(split_w) == 2:
                    cut = len(split_w[0])
                    row_groups = [word_specs[:cut], word_specs[cut:]]
                else:
                    row_groups = [word_specs]

            # 3. Fit each row cleanly within max_row_w and position centers in safe top sky zone (y=62..138)
            rows_positioned: List[List[WordSlot]] = []
            y_centers = [68, 134] if len(row_groups) == 2 else [96]

            for r_idx, grp in enumerate(row_groups):
                r_widths = [self.glyphs.measure_text(sp[0]["word"], sp[1], sp[2])[0] for sp in grp]
                r_total = sum(r_widths) + space_w * max(0, len(grp) - 1)
                if r_total > max_row_w:
                    shrink = max_row_w / max(1.0, float(r_total))
                    for sp in grp:
                        sp[2] = max(24, int(round(sp[2] * shrink)))
                    r_widths = [self.glyphs.measure_text(sp[0]["word"], sp[1], sp[2])[0] for sp in grp]
                    r_total = sum(r_widths) + space_w * max(0, len(grp) - 1)

                cursor_x = (WIDTH - r_total) // 2
                cy = y_centers[r_idx]
                row_slots: List[WordSlot] = []
                for sp, ww in zip(grp, r_widths):
                    row_slots.append(WordSlot(
                        word_dict=sp[0],
                        cx=cursor_x + ww // 2,
                        cy=cy,
                        font_name=sp[1],
                        font_size=sp[2],
                        shader_active=sp[3],
                        glow_color=sp[4],
                        is_punch=sp[5],
                    ))
                    cursor_x += ww + space_w
                rows_positioned.append(row_slots)

            prev_end = self.lines_raw[line_idx - 1]["end"] if line_idx > 0 else 0.0
            next_start = self.lines_raw[line_idx + 1]["start"] if line_idx + 1 < n else self.total_dur
            vis_start = max(prev_end + 0.04 if line_idx > 0 else 0.0, line["start"] - 0.16)
            vis_end = min(next_start - 0.04 if line_idx + 1 < n else self.total_dur, line["end"] + 0.25)

            out.append(LaidOutLine(
                line_idx=line_idx,
                start=line["start"],
                end=line["end"],
                vis_start=vis_start,
                vis_end=max(line["end"], vis_end),
                is_chorus=is_chorus,
                rows=rows_positioned,
            ))
        return out

    def is_singing_intensity(self, t: float, ptr: int) -> float:
        n = len(self.laid_out)
        for idx in range(max(0, ptr - 1), min(n, ptr + 2)):
            ln = self.laid_out[idx]
            if ln.start - 0.05 <= t <= ln.end + 0.05:
                for row in ln.rows:
                    for ws_slot in row:
                        w = ws_slot.word_dict
                        if w["start"] <= t <= w["end"]:
                            p = (t - w["start"]) / max(0.05, w["end"] - w["start"])
                            return 0.45 + 0.55 * abs(math.sin(p * math.pi * 2.0 + 0.4))
        return 0.0

    def render_overlay(self, frame: np.ndarray, t: float, beat: float, line_ptr: int) -> int:
        n = len(self.laid_out)
        while line_ptr < n and self.laid_out[line_ptr].vis_end < t - 0.1:
            line_ptr += 1

        # Psychedelic Opening Title Card before vocals enter
        if t < max(0.0, self.singing_start - 0.35):
            fade_in = clamp01(t / 1.1)
            fade_out = clamp01((self.singing_start - 0.35 - t) / 0.75)
            op = min(fade_in, fade_out)
            if op > 0.02:
                title_g = self.glyphs.render_glyph(
                    "SAUCER SHINE & BIGFOOT SHOES", font_name="Shrikhand", size=64,
                    fill_style="tangerine_dream", outline_w=6, outline_color="plum_dark",
                    depth_3d=10, color_3d="hot_pink", t=t
                )
                sub_g = self.glyphs.render_glyph(
                    "104 BPM PSYCHEDELIC CRYPTID JAM", font_name="Righteous", size=34,
                    fill_style="lavender_haze", outline_w=4, outline_color="plum_dark",
                    depth_3d=6, color_3d="deep_indigo", t=t
                )
                tx = (WIDTH - title_g.shape[1]) // 2
                ty = 42
                PostFX.glow(frame, title_g[..., 3], tx, ty, color="tangerine", radius=25)
                blend_bgra(frame, title_g, tx, ty, opacity=op)
                blend_bgra(frame, sub_g, (WIDTH - sub_g.shape[1]) // 2, ty + title_g.shape[0] - 8, opacity=op)
                PostFX.glints(frame, [(tx + 36, ty + 24), (tx + title_g.shape[1] - 36, ty + 28)], t)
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
                for slot in row:
                    w_dict = slot.word_dict
                    ws, we = w_dict["start"], w_dict["end"]
                    w_txt = w_dict["word"]

                    if t < ws:
                        fill_st = "solid"
                        col = "silver" if active_line.is_chorus else "cream"
                        glow_on = False
                        depth = 5
                        scale = 1.0
                        chromatic_on = False
                        c3d = "deep_indigo"
                        bob_px = 0
                    elif ws <= t <= we:
                        wp = (t - ws) / max(0.05, we - ws)
                        fill_st = slot.shader_active
                        col = "gold"
                        glow_on = True
                        depth = 9 if (active_line.is_chorus or slot.is_punch) else 7
                        scale = (1.11 if slot.is_punch else 1.08) + 0.05 * math.sin(min(1.0, wp * 2.2) * math.pi)
                        chromatic_on = (slot.is_punch and wp < 0.42)
                        c3d = "hot_pink" if active_line.is_chorus else "plum_dark"
                        bob_px = int(round(-4.0 * math.sin(min(1.0, wp) * math.pi)))
                    else:
                        fill_st = slot.shader_active if slot.shader_active in TextureEngine.STATIC_SHADERS else "honey_gold"
                        col = "cream"
                        glow_on = False
                        depth = 5
                        scale = 1.0
                        chromatic_on = False
                        c3d = "deep_indigo"
                        bob_px = 0

                    glyph = self.glyphs.render_glyph(
                        w_txt,
                        font_name=slot.font_name,
                        size=slot.font_size,
                        fill_style=fill_st,
                        color=col,
                        outline_w=5,
                        outline_color="plum_dark",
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

                    gx = slot.cx - glyph.shape[1] // 2
                    gy = slot.cy + slide_y + bob_px - glyph.shape[0] // 2

                    if glow_on:
                        PostFX.glow(frame, glyph[..., 3], gx, gy, color=slot.glow_color, radius=21)

                    blend_bgra(frame, glyph, gx, gy, opacity=line_alpha)

                    if ws <= t <= we:
                        wp = (t - ws) / max(0.05, we - ws)
                        if active_line.is_chorus and slot.is_punch and wp < 0.52:
                            PostFX.shockwave(
                                frame, slot.cx, slot.cy + slide_y, wp / 0.52,
                                max_r=170, color=slot.glow_color
                            )
                        if active_line.is_chorus or beat > 0.62:
                            PostFX.glints(
                                frame,
                                [(slot.cx - glyph.shape[1] // 3, slot.cy - 16),
                                 (slot.cx + glyph.shape[1] // 3, slot.cy + 12)],
                                t,
                            )

        return line_ptr


def render_music_video(
    aligned_result: Dict[str, Any],
    audio_path: str,
    out_mp4: str,
    show_hud: bool = False,
    offline_fonts: bool = False,
):
    fm = FontManager(FONTS_CACHE_DIR, allow_download=not offline_fonts)
    fm.prefetch_pack(ALL_67_FONTS)

    print("[*] Building 5-Act psychedelic scenery, Doughnut UFO & 7-cryptid cast...")
    scene_assets = build_scene_assets(aligned_result)
    print("[*] Extracting audio bass envelope for 104 BPM + live fuzz groove...")
    audio_env = AudioEnvelope(audio_path, fps=FPS)
    print("[*] Computing 67-font per-word layouts & normalizing font metrics...")
    choreo = SaucerLyricChoreographer(aligned_result, fm)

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

            frame = render_saucer_frame(t, scene_assets, beat=beat, sing_open=smooth_sing)
            line_ptr = choreo.render_overlay(frame, t, beat=beat, line_ptr=line_ptr)

            if show_hud:
                mm, ss = int(t // 60), t % 60
                dark, lav, aur, dawn = scene_assets["director"].sky_phase(t)
                cv2.putText(
                    frame,
                    f"{mm:02d}:{ss:05.2f} | beat={beat:.2f} | dark={dark:.2f} haze={lav:.2f} dawn={dawn:.2f}",
                    (20, HEIGHT - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 245, 255), 1, cv2.LINE_AA,
                )

            try:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            except BrokenPipeError:
                break

            if (f_idx + 1) % 300 == 0 or f_idx == total_frames - 1:
                el = time.time() - t0
                fps_done = (f_idx + 1) / max(0.01, el)
                eta = (total_frames - f_idx - 1) / max(0.1, fps_done)
                print(
                    f"  Frame {f_idx + 1}/{total_frames} ({100.0 * (f_idx + 1) / total_frames:5.1f}%) | "
                    f"{fps_done:4.1f} fps | ETA {eta:5.1f}s"
                )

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

    print(f"[+] Full Saucer Shine & Bigfoot Shoes music video exported in {time.time() - t0:.2f}s -> {out_mp4}")


# ==============================================================================
# 7. CLI ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="End-to-end 'Saucer Shine & Bigfoot Shoes' AI-Aligned Psychedelic Music Video Maker"
    )
    parser.add_argument("--audio", default="song.mp3", help="Input audio file (default: song.mp3)")
    parser.add_argument("--lyrics", default=None, help="Optional lyrics .txt override")
    parser.add_argument("--out", default="saucer_shine_music_video.mp4", help="Output MP4 filename")
    parser.add_argument("--aligned-json", default=None, help="Path to save/load aligned JSON")
    parser.add_argument("--force-align", action="store_true", help="Re-run Demucs + CTC alignment even if JSON exists")
    parser.add_argument("--force-stem", action="store_true", help="Re-run Demucs even if cached vocal stem exists")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs model (htdemucs or htdemucs_ft)")
    parser.add_argument("--offline-fonts", action="store_true", help="Skip Google Fonts download and use local/system fonts")
    parser.add_argument("--hud", action="store_true", help="Show timestamp & scene phase debug HUD at bottom-left")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        raise FileNotFoundError(
            f"Could not find '{args.audio}' in {BASE_DIR}. Run this script in the folder containing song.mp3 or pass --audio."
        )

    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics_text = f.read()
    else:
        lyrics_text = DEFAULT_SAUCER_LYRICS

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