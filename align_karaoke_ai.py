#!/usr/bin/env python3
"""
align_karaoke_ai.py
===================
End-to-end pretrained neural lyric forced aligner + debug MP4 generator:
  1. Redirects ALL PyTorch / Demucs / HuggingFace model downloads into ./models_cache/
     so weights (~1.3 GB total) are stored locally and reused offline.
  2. Separates clean vocals via Demucs (htdemucs) using FFmpeg + SciPy WAV I/O
     and caches stems in ./stems_cache/.
  3. Runs frame-accurate 20ms CTC forced alignment via ctc-forced-aligner (MMS-300M)
     with 4s chunk overlap context to avoid 30s boundary glitches (e.g. at 2:00).
  4. Calibrates vocab log-probs (cols 0..30) separately from <star> (col 31 = 0.0):
       - Silent frames (< sil_thr): boosts <blank> so words cannot snap onto bleed/static.
       - Active singing (>= sil_thr): gently debiases <blank> (-0.35) on held vowels
         while keeping <star>=0.0 so overlapping ad-libs are absorbed naturally.
  5. Refines line-final held notes (max 1.8s), rescues any single held-then-fastforward
     line glitch, and renders karaoke_output.mp4 with exact word highlighting & debug HUD.
"""

import os
import sys
import gc
import re
import json
import time
import inspect
import argparse
import difflib
import subprocess

# ==============================================================================
# 0. ENV GUARDS & MODEL CACHE REDIRECTION BEFORE IMPORTING TORCH / CV2
# ==============================================================================
BASE_DIR = os.path.abspath(".")
MODELS_CACHE_DIR = os.path.join(BASE_DIR, "models_cache")
STEMS_CACHE_DIR = os.path.join(BASE_DIR, "stems_cache")
os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
os.makedirs(STEMS_CACHE_DIR, exist_ok=True)

os.environ["TORCH_HOME"] = os.path.join(MODELS_CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(MODELS_CACHE_DIR, "huggingface")
os.environ["HF_HUB_CACHE"] = os.path.join(MODELS_CACHE_DIR, "huggingface", "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
os.environ["XDG_CACHE_HOME"] = MODELS_CACHE_DIR

# Prevent macOS OpenMP / HuggingFace tokenizers thread teardown malloc crashes
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
import cv2
import torch

try:
    from demucs.pretrained import get_model as demucs_get_model
    from demucs.apply import apply_model as demucs_apply_model
except ImportError:
    print("[!] Missing 'demucs'. Install with:")
    print("    pip install demucs opencv-python scipy numpy git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git")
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


# ==============================================================================
# 1. AUDIO DECODING & CACHED DEMUCS VOCAL SEPARATION (ZERO TORCHCODEC ISSUES)
# ==============================================================================
def ensure_default_mp3(audio_path):
    if os.path.exists(audio_path) and os.path.getsize(audio_path) > 10000:
        return audio_path
    if os.path.basename(audio_path) == "rick_astley.mp3":
        for cand in ("rick_astley.txt", "input_file_2.txt", "input_file_0.txt"):
            if os.path.exists(cand):
                with open(cand, "rb") as f:
                    if b"--- PAYLOAD START ---" in f.read(300):
                        import music_txt_encoder
                        music_txt_encoder.decode_txt_to_mp3(cand, audio_path)
                        return audio_path
    raise FileNotFoundError(f"Audio file not found: {audio_path}")


def decode_audio_ffmpeg(audio_path, sr=44100, channels=2):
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
        arr = arr.reshape(-1, channels).T  # (C, N)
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


def separate_vocals_demucs(audio_path, model_name="htdemucs", shifts=1, force=False):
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


# ==============================================================================
# 2. VOCAL ENVELOPE & SAFE 31+1 CTC EMISSION CALIBRATION
# ==============================================================================
def _compute_vocal_envelope(vocals_wav):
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
    hop = max(1, int(round(0.01 * sr)))  # 10ms frames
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
    emissions,
    stride_ms,
    rms_sm,
    sil_thr,
    active_thr,
    vocab_size,
    blank_id=0,
    blank_bias=0.35,
    silence_boost=4.0,
    star_penalty=0.0,
):
    """
    Calibrates ctc_forced_aligner emissions safely without corrupting <star>:
      - Modifies ONLY vocab columns [:, :vocab_size] inside log_softmax.
      - Keeps <star> (col 31) = 0.0 by default so overlapping ad-libs and
        instrumental breaks are absorbed naturally without holding words across them.
    """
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


# ==============================================================================
# 3. TOKEN MAPPING & SINGING-AWARE VOCAL ENVELOPE REFINEMENT
# ==============================================================================
def _norm_tok(s):
    return re.sub(r"[^a-z0-9']+", "", s.lower())


def _est_syllables(word):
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
    """
    Surgical rescue for a single line where one word (or gap) is anomalously
    long (>= 1.45s) AND the following >= 2 words in that same line are crushed
    (< 0.12s/word avg). Caps total span so it never stretches across ad-libs.
    """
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

    # 1) Trim leading dead silence from w.start
    for w in flat_words:
        f0 = max(0, min(n_fr - 1, int(round(w["start"] * 100))))
        f1 = max(f0 + 1, min(n_fr, int(round(w["end"] * 100))))
        if rms_sm[f0] < sil_thr:
            active = np.where(rms_sm[f0:f1] >= sil_thr)[0]
            if len(active) > 0:
                new_s = (f0 + int(active[0])) * 0.01
                if new_s < w["end"] - 0.04:
                    w["start"] = new_s

    # 2) Extend line-final held notes (capped at 1.8s) when vocals stay loud
    for idx, w in enumerate(flat_words):
        if id(w) not in line_final_ids:
            continue
        next_s = flat_words[idx + 1]["start"] if idx + 1 < len(flat_words) else total_sec
        gap_after = next_s - w["end"]
        if gap_after > 0.12:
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
                        if quiet_run >= 8:  # 80ms drop = note truly ended
                            break
                if last_loud > f_cur:
                    w["end"] = min(next_s - 0.02, (last_loud + 2) * 0.01)

    # 3) Gently expand collapsed words (< min_dur) into adjacent active vocal space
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

    # 4) Rescue any single held-then-fastforward glitched line
    for lw in lines_words:
        _rebalance_held_then_fastforward_line(lw, rms_sm, sil_thr)

    # 5) Enforce strict rounding & monotonicity across all words
    prev_end = 0.0
    for w in flat_words:
        w["start"] = round(max(prev_end, w["start"]), 3)
        w["end"] = round(max(w["start"] + 0.02, w["end"]), 3)
        w["score"] = round(w.get("score", 0.0), 4)
        prev_end = w["end"]

    return total_sec


def align_song_neural(
    audio_path,
    lyrics_text,
    language="eng",
    demucs_model="htdemucs",
    demucs_shifts=1,
    batch_size=4,
    window_size=30,
    context_size=4,
    blank_bias=0.35,
    silence_boost=4.0,
    star_penalty=0.0,
    star_frequency="segment",
    merge_threshold=0.0,
    force_stem=False,
):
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

    print(f"[*] Running MMS-300M emissions & CTC forced alignment (context={context_size}s, star_penalty={star_penalty})...")
    emissions, stride = generate_emissions(alignment_model, audio_waveform, **em_kwargs)

    del alignment_model, audio_waveform
    _clear_torch_cache()

    vocab_dict = alignment_tokenizer.get_vocab()
    blank_id = vocab_dict.get("<blank>", 0)
    emissions = _calibrate_emissions_with_vocals(
        emissions=emissions,
        stride_ms=stride,
        rms_sm=rms_sm,
        sil_thr=sil_thr,
        active_thr=active_thr,
        vocab_size=len(vocab_dict),
        blank_id=blank_id,
        blank_bias=blank_bias,
        silence_boost=silence_boost,
        star_penalty=star_penalty,
    )

    prep_sig = inspect.signature(preprocess_text).parameters
    prep_kwargs = {"language": language}
    if "split_size" in prep_sig:
        prep_kwargs["split_size"] = "word"
    if "star_frequency" in prep_sig:
        prep_kwargs["star_frequency"] = star_frequency

    try:
        tokens_starred, text_starred = preprocess_text(full_text, romanize=True, **prep_kwargs)
    except Exception as exc:
        print(f"[!] romanize=True fallback to romanize=False ({exc})")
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
            "alignment_model": "MahmoudAshraf/mms-300m-1130-forced-aligner",
            "models_cache_dir": MODELS_CACHE_DIR,
            "context_size": context_size,
            "star_frequency": star_frequency,
            "star_penalty": star_penalty,
            "blank_bias": blank_bias,
            "silence_boost": silence_boost,
            "total_duration": round(total_dur, 3),
            "singing_start": aligned_lines[0]["start"],
            "singing_end": aligned_lines[-1]["end"],
            "num_lines": len(aligned_lines),
            "runtime_sec": round(time.time() - t_total0, 3),
        },
        "lines": aligned_lines,
    }


def export_lrc(result):
    def fmt(sec):
        m = int(sec // 60)
        s = sec % 60
        return f"{m:02d}:{s:05.2f}"

    out = []
    for l in result["lines"]:
        parts = [f"<{fmt(w['start'])}> {w['word']}" for w in l["words"]]
        out.append(f"[{fmt(l['start'])}] " + " ".join(parts))
    return "\n".join(out)


# ==============================================================================
# 4. DEBUG KARAOKE MP4 RENDERER (ORIGINAL MP3 + EXACT WORD CAPTIONS ON TOP)
# ==============================================================================
def render_debug_mp4(result, audio_path, out_mp4="karaoke_output.mp4", fps=30.0, width=960, height=540):
    lines = result.get("lines", [])
    total_dur = max(0.5, float(result.get("metadata", {}).get("total_duration", 0.0)))
    total_frames = max(1, int(np.ceil(total_dur * fps)))

    base_canvas = np.zeros((height, width, 3), dtype=np.uint8)
    grad = np.linspace(26, 12, height, dtype=np.uint8)[:, None, None]
    base_canvas[:, :, 0] = grad[:, :, 0]
    base_canvas[:, :, 1] = np.clip(grad[:, :, 0].astype(np.int32) - 4, 0, 255).astype(np.uint8)
    base_canvas[:, :, 2] = np.clip(grad[:, :, 0].astype(np.int32) + 8, 0, 255).astype(np.uint8)

    tl_x0, tl_x1 = 24, width - 24
    tl_y0, tl_y1 = 76, 92
    tl_w = max(10, tl_x1 - tl_x0)
    cv2.rectangle(base_canvas, (tl_x0, tl_y0), (tl_x1, tl_y1), (45, 48, 60), -1)
    for l in lines:
        bx0 = tl_x0 + int((l["start"] / total_dur) * tl_w)
        bx1 = max(bx0 + 1, min(tl_x1, tl_x0 + int((l["end"] / total_dur) * tl_w)))
        cv2.rectangle(base_canvas, (bx0, tl_y0 + 2), (bx1, tl_y1 - 2), (55, 130, 85), -1)
    cv2.rectangle(base_canvas, (tl_x0, tl_y0), (tl_x1, tl_y1), (90, 95, 115), 1)

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps}",
        "-i", "pipe:0",
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        out_mp4,
    ]

    print(f"[*] Rendering debug MP4 ({width}x{height} @ {fps:.0f}fps, {total_frames} frames) -> {out_mp4}...")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    font = cv2.FONT_HERSHEY_DUPLEX
    line_ptr = 0
    num_lines = len(lines)

    try:
        for f_idx in range(total_frames):
            frame = base_canvas.copy()
            t = f_idx / fps

            while line_ptr < num_lines and lines[line_ptr]["end"] < t - 0.25:
                line_ptr += 1

            curr_idx = None
            next_idx = None
            scan_start = max(0, line_ptr - 1)
            for idx in range(scan_start, num_lines):
                l = lines[idx]
                if l["start"] <= t < l["end"] or (t == l["end"] and idx == num_lines - 1):
                    curr_idx = idx
                if l["start"] > t and next_idx is None:
                    next_idx = idx
                    if curr_idx is not None:
                        break
                if l["start"] > t + 1.0 and next_idx is not None:
                    break

            is_lingering = False
            if curr_idx is None:
                for idx in range(min(num_lines - 1, line_ptr + 1), max(-1, scan_start - 1), -1):
                    l = lines[idx]
                    next_s = lines[idx + 1]["start"] if idx + 1 < num_lines else 1e9
                    if l["end"] <= t <= min(l["end"] + 0.18, next_s):
                        curr_idx = idx
                        is_lingering = True
                        break

            mm, ss = int(t // 60), t % 60
            cv2.putText(
                frame,
                f"t = {mm:02d}:{ss:06.3f} ({t:6.2f}s / {total_dur:6.2f}s)",
                (24, 30), font, 0.60, (235, 240, 255), 1, cv2.LINE_AA
            )
            px = tl_x0 + int(np.clip(t / total_dur, 0.0, 1.0) * tl_w)
            cv2.line(frame, (px, tl_y0 - 4), (px, tl_y1 + 4), (0, 225, 255), 2)

            if curr_idx is not None:
                curr_line = lines[curr_idx]
                words = curr_line["words"]
                active_w = None
                for wi, w in enumerate(words):
                    if w["start"] <= t < w["end"] or (t == w["end"] and wi == len(words) - 1):
                        active_w = w
                        break

                st_str = f"LINE {curr_idx:02d} [{curr_line['start']:.2f}s - {curr_line['end']:.2f}s]"
                if is_lingering:
                    st_str += " (END)"
                (st_w, _), _ = cv2.getTextSize(st_str, font, 0.60, 1)
                cv2.putText(frame, st_str, (max(24, width - 24 - st_w), 30), font, 0.60, (110, 240, 160), 1, cv2.LINE_AA)

                if active_w is not None:
                    w_dbg = f"SAYING: '{active_w['word']}' [{active_w['start']:.2f}s - {active_w['end']:.2f}s] (score={active_w.get('score', 0):.2f})"
                    cv2.putText(frame, w_dbg[:86], (24, 58), font, 0.52, (0, 225, 255), 1, cv2.LINE_AA)
                else:
                    cv2.putText(frame, "INTRA-LINE PAUSE / BREATH", (24, 58), font, 0.52, (180, 185, 205), 1, cv2.LINE_AA)

                if curr_idx > 0:
                    cv2.putText(frame, lines[curr_idx - 1]["text"][:78], (24, int(height * 0.44)), font, 0.52, (125, 130, 145), 1, cv2.LINE_AA)

                scale = 0.95
                word_strs = [w["word"] + (" " if wi < len(words) - 1 else "") for wi, w in enumerate(words)]
                while scale > 0.34:
                    ww_list = [cv2.getTextSize(ws, font, scale, 2)[0][0] for ws in word_strs]
                    total_w = sum(ww_list)
                    if total_w <= width - 40:
                        break
                    scale -= 0.04
                else:
                    ww_list = [cv2.getTextSize(ws, font, scale, 2)[0][0] for ws in word_strs]
                    total_w = sum(ww_list)

                x_cursor = max(20, (width - total_w) // 2)
                y_cap = int(height * 0.60)
                for w, w_str, ww in zip(words, word_strs, ww_list):
                    word_only_w = cv2.getTextSize(w["word"], font, scale, 2)[0][0]
                    if t >= w["end"]:
                        color, prog = (85, 235, 140), 1.0
                    elif t >= w["start"]:
                        color = (0, 225, 255)
                        prog = (t - w["start"]) / max(0.01, w["end"] - w["start"])
                    else:
                        color, prog = (225, 228, 238), 0.0

                    cv2.putText(frame, w_str, (x_cursor, y_cap), font, scale, color, 2, cv2.LINE_AA)
                    bar_y = y_cap + 12
                    cv2.line(frame, (x_cursor, bar_y), (x_cursor + word_only_w, bar_y), (60, 65, 80), 2)
                    if prog > 0.0:
                        fill_x = x_cursor + int(round(min(1.0, prog) * word_only_w))
                        bar_col = (0, 225, 255) if prog < 1.0 else (85, 235, 140)
                        cv2.line(frame, (x_cursor, bar_y), (fill_x, bar_y), bar_col, 3)
                    x_cursor += ww

                l_prog = float(np.clip((t - curr_line["start"]) / max(0.05, curr_line["end"] - curr_line["start"]), 0.0, 1.0))
                bar_top = int(height * 0.72)
                cv2.rectangle(frame, (24, bar_top), (width - 24, bar_top + 6), (45, 50, 65), -1)
                cv2.rectangle(frame, (24, bar_top), (24 + int(l_prog * (width - 48)), bar_top + 6), (0, 225, 255), -1)
            else:
                idle_tag = "INSTRUMENTAL / SILENCE" if next_idx is not None else "OUTRO / END"
                (it_w, _), _ = cv2.getTextSize(idle_tag, font, 0.60, 1)
                cv2.putText(frame, idle_tag, (max(24, width - 24 - it_w), 30), font, 0.60, (160, 170, 190), 1, cv2.LINE_AA)
                if next_idx is not None:
                    wait_sec = max(0.0, lines[next_idx]["start"] - t)
                    cv2.putText(
                        frame,
                        f"Next line {next_idx:02d} in {wait_sec:5.2f}s (at {lines[next_idx]['start']:.2f}s)",
                        (24, 58), font, 0.52, (180, 195, 220), 1, cv2.LINE_AA
                    )
                    idle_msg = "(Instrumental / Wait...)"
                    (im_w, _), _ = cv2.getTextSize(idle_msg, font, 0.80, 2)
                    cv2.putText(frame, idle_msg, (max(20, (width - im_w) // 2), int(height * 0.58)), font, 0.80, (130, 140, 160), 2, cv2.LINE_AA)

            if next_idx is not None and (curr_idx is None or next_idx == curr_idx + 1):
                nxt = lines[next_idx]
                nxt_txt = f"NEXT [{nxt['start']:.2f}s - {nxt['end']:.2f}s]: {nxt['text']}"
                cv2.putText(frame, nxt_txt[:86], (24, height - 32), font, 0.52, (165, 172, 195), 1, cv2.LINE_AA)

            try:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            except BrokenPipeError:
                break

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

    print(f"[+] Rendered debug MP4 in {time.time() - t0:.2f}s -> {out_mp4}")
    return out_mp4


def main():
    parser = argparse.ArgumentParser(description="Demucs + CTC-Forced-Aligner karaoke aligner & MP4 generator.")
    parser.add_argument("--audio", default="rick_astley.mp3", help="Input audio/video file (default: rick_astley.mp3)")
    parser.add_argument("--lyrics", default=None, help="Optional path to plain-text lyrics (.txt); defaults to Rick Astley lyrics")
    parser.add_argument("--language", default="eng", help="ISO-639-3 language code (default: eng)")
    parser.add_argument("--demucs-model", default="htdemucs", help="Demucs model (htdemucs or htdemucs_ft)")
    parser.add_argument("--demucs-shifts", type=int, default=1, help="Demucs random shift averaging (1=fast, 2-4=cleaner)")
    parser.add_argument("--batch-size", type=int, default=4, help="CTC batch size (default: 4)")
    parser.add_argument("--window-size", type=int, default=30, help="CTC chunk window seconds (default: 30)")
    parser.add_argument("--context-size", type=int, default=4, help="CTC chunk overlap seconds (default: 4)")
    parser.add_argument("--blank-bias", type=float, default=0.35, help="Active-vocal <blank> debias (default: 0.35)")
    parser.add_argument("--silence-boost", type=float, default=4.0, help="Silent-frame <blank> boost (default: 4.0)")
    parser.add_argument("--star-penalty", type=float, default=0.0, help="Active-vocal <star> penalty (default: 0.0 keeps ad-libs skippable)")
    parser.add_argument("--star-frequency", default="segment", choices=["segment", "edges"], help="Wildcard <star> placement (default: segment)")
    parser.add_argument("--merge-threshold", type=float, default=0.0, help="CTC segment merge threshold (default: 0.0)")
    parser.add_argument("--force-stem", action="store_true", help="Re-run Demucs even if cached vocal stem exists")
    parser.add_argument("--out-json", default=None, help="Output JSON path")
    parser.add_argument("--out-lrc", default=None, help="Output LRC path")
    parser.add_argument("--out-mp4", default="karaoke_output.mp4", help="Output debug MP4 path")
    parser.add_argument("--no-render", action="store_true", help="Skip MP4 video rendering")
    args = parser.parse_args()

    audio_path = ensure_default_mp3(args.audio)
    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            lyrics_text = f.read()
    else:
        lyrics_text = DEFAULT_RICK_LYRICS

    stem_base = os.path.splitext(os.path.basename(audio_path))[0]
    out_json = args.out_json or f"{stem_base}_aligned.json"
    out_lrc = args.out_lrc or f"{stem_base}_aligned.lrc"

    result = align_song_neural(
        audio_path=audio_path,
        lyrics_text=lyrics_text,
        language=args.language,
        demucs_model=args.demucs_model,
        demucs_shifts=args.demucs_shifts,
        batch_size=args.batch_size,
        window_size=args.window_size,
        context_size=args.context_size,
        blank_bias=args.blank_bias,
        silence_boost=args.silence_boost,
        star_penalty=args.star_penalty,
        star_frequency=args.star_frequency,
        merge_threshold=args.merge_threshold,
        force_stem=args.force_stem,
    )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(out_lrc, "w", encoding="utf-8") as f:
        f.write(export_lrc(result))

    print(f"\n[+] Saved JSON -> {out_json}")
    print(f"[+] Saved LRC  -> {out_lrc}")
    print(f"[+] Span: {result['metadata']['singing_start']:.2f}s -> {result['metadata']['singing_end']:.2f}s "
          f"({result['metadata']['num_lines']} lines, total runtime {result['metadata']['runtime_sec']:.2f}s)")

    print("\nSample Aligned Lines:")
    for idx in (0, 1, 4, 5, 6, 13, 30, 31, 32, 33, 34, 40, 52, 57):
        if idx < len(result["lines"]):
            l = result["lines"][idx]
            preview = " | ".join(f"{w['word']}({w['start']:.2f}-{w['end']:.2f})" for w in l["words"])
            print(f"  [{idx:02d}] {l['start']:6.2f}s->{l['end']:6.2f}s | {preview}")

    if not args.no_render:
        render_debug_mp4(result, audio_path=audio_path, out_mp4=args.out_mp4)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "darwin":
        os._exit(0)
