#!/usr/bin/env python3
"""
THE HIDDEN MATH THAT CONTROLS EVERY POKER HAND (4m 34s, 1080p HD)
Pro YouTube Motion Graphics + Procedural Stereo SFX + macOS `say` TTS + SRT/Kinetic Captions
Usage:
  pip install opencv-python numpy pillow
  brew install ffmpeg          # optional, for auto-muxing MP4 + audio
  python3 poker_math_pro.py    # full 1080p 30fps render + Mac TTS + SFX + Captions
  python3 poker_math_pro.py --preview        # fast 720p 15fps preview
  python3 poker_math_pro.py --no-tts --no-captions  # clean visuals + SFX stem + SRT
"""

import argparse, math, os, platform, shutil, subprocess, time, wave
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOTAL_DURATION = 274.0
SR = 44100
W, H = 1920, 1080

C_CYAN   = (0, 229, 255)
C_MINT   = (0, 245, 155)
C_CORAL  = (255, 59, 107)
C_GOLD   = (255, 184, 0)
C_VIOLET = (181, 101, 255)
C_WHITE  = (245, 247, 250)
C_MUTED  = (148, 160, 178)

NARRATION_CUES = [
    (0.4,  4.2,  "Every poker hand is secretly controlled by four invisible math engines.", [("four invisible math engines", C_CYAN)]),
    (4.6,  9.5,  "Look at this spot. You hold Ace-King of Spades. Your opponent holds Pocket Queens.", [("Ace-King of Spades", C_CYAN), ("Pocket Queens", C_CORAL)]),
    (9.9,  15.2, "The flop lands Nine of Spades, Seven of Diamonds, Two of Spades. Just Ace-High.", [("Just Ace-High", C_GOLD)]),
    (15.6, 21.0, "There's two hundred dollars in the pot, and your opponent shoves two hundred all-in.", [("shoves two hundred all-in", C_CORAL)]),
    (21.4, 25.5, "Ninety-five percent of amateurs think: I have Ace-High, I'm beat, fold.", [("I'm beat, fold", C_CORAL)]),
    (25.9, 29.6, "Wait. Mathematically, YOU are actually the favorite. Here is why.", [("YOU are actually the favorite", C_MINT)]),

    (30.4, 35.5, "Engine one: Pot Odds — the hidden price tag behind every single bet.", [("Pot Odds", C_GOLD), ("hidden price tag", C_CYAN)]),
    (36.0, 42.0, "Suppose there's two hundred in the pot, and your opponent bets one hundred dollars.", [("two hundred", C_GOLD), ("one hundred dollars", C_CORAL)]),
    (42.5, 48.5, "Most players divide one hundred by two hundred and assume they need fifty percent to call.", [("fifty percent", C_CORAL)]),
    (49.0, 55.0, "Wrong. Once you call, the final pot holds four hundred dollars total.", [("four hundred dollars total", C_CYAN)]),
    (55.5, 61.5, "One hundred divided by four hundred equals twenty-five percent break-even equity.", [("twenty-five percent", C_MINT)]),
    (62.0, 69.5, "Smaller bets hand you massive discounts. A half-pot bet only demands twenty-five percent.", [("twenty-five percent", C_CYAN)]),

    (70.4, 76.5, "Engine two: Outs and the Rule of Four and Two — instant table probability.", [("Rule of Four and Two", C_CYAN)]),
    (77.0, 83.5, "Say you hold King-Queen of Spades on a Jack-Eight-Three flop with two spades.", [("King-Queen of Spades", C_CYAN)]),
    (84.0, 90.5, "There are thirteen spades in the deck. Four are visible, leaving nine hidden flush outs.", [("nine hidden flush outs", C_CYAN)]),
    (91.0, 97.5, "On the flop with two cards coming, multiply outs by four: nine times four is thirty-six percent.", [("nine times four is thirty-six percent", C_MINT)]),
    (98.0, 104.5, "Miss on the turn? With one card left, multiply by two: nine times two is eighteen percent.", [("nine times two is eighteen percent", C_GOLD)]),
    (105.0, 114.5, "Run two thousand Monte Carlo simulations right now, and equity locks straight onto thirty-five percent.", [("Monte Carlo simulations", C_CYAN), ("thirty-five percent", C_MINT)]),

    (115.4, 121.5, "Engine three: Expected Value — how pros think across ten thousand parallel universes.", [("Expected Value", C_MINT)]),
    (122.0, 129.0, "If you call on the turn with eighteen percent equity when pot odds demand twenty-five, you lose money.", [("you lose money", C_CORAL)]),
    (129.5, 137.0, "Even if you spike a lucky river spade, that call still burns twenty-one dollars of EV long-term.", [("burns twenty-one dollars of EV", C_CORAL)]),
    (137.5, 145.0, "Flip the script. With fifteen outs and fifty-four percent equity, calling prints plus one-twenty-four EV.", [("plus one-twenty-four EV", C_MINT)]),
    (145.5, 154.0, "Watch one thousand simulated hands. Early variance makes the gambler look like a genius.", [("Early variance", C_GOLD), ("gambler", C_CORAL)]),
    (154.5, 164.5, "Then reality hits. The plus-EV shark ignores one bad beat and relentlessly prints six figures.", [("plus-EV shark", C_MINT), ("prints six figures", C_GOLD)]),

    (165.4, 172.0, "Engine four: Position and the thirteen-by-thirteen GTO Hand Matrix.", [("thirteen-by-thirteen GTO Hand Matrix", C_CYAN)]),
    (172.5, 179.5, "Every starting hand lives inside these one hundred sixty-nine cells. Pairs on the diagonal.", [("one hundred sixty-nine cells", C_GOLD)]),
    (180.0, 187.5, "Under the Gun, five players act behind you. You only open the tightest fourteen percent core.", [("tightest fourteen percent", C_GOLD)]),
    (188.0, 195.5, "Slide onto the Button, and you act last on every street. Your range explodes to forty-eight percent.", [("forty-eight percent", C_MINT)]),
    (196.0, 203.0, "Take King-Jack Offsuit. First to act, it is a disciplined fold. On the Button, it is a mandatory raise.", [("King-Jack Offsuit", C_CYAN), ("mandatory raise", C_MINT)]),
    (203.5, 209.5, "Position lets you realize one hundred fifteen percent of your equity instead of seventy-five.", [("one hundred fifteen percent", C_MINT)]),

    (210.4, 217.5, "Bonus mastery: Polarized Bluffing and Minimum Defense Frequency.", [("Polarized Bluffing", C_VIOLET), ("Minimum Defense Frequency", C_MINT)]),
    (218.0, 225.5, "Great players bet a polarized range: their absolute monster hands, plus pure air bluffs.", [("monster hands", C_GOLD), ("pure air bluffs", C_VIOLET)]),
    (226.0, 234.5, "Bet full pot, and math says include thirty-three percent bluffs — one bluff for every two value hands.", [("thirty-three percent bluffs", C_VIOLET), ("two value hands", C_GOLD)]),
    (235.0, 244.5, "And when facing a pot-sized bet, you must defend fifty percent of your range, or bluffs auto-profit.", [("defend fifty percent", C_MINT)]),

    (245.4, 250.3, "Now return to our opening nightmare. Ace-King of Spades versus Pocket Queens.", [("Ace-King of Spades", C_CYAN), ("Pocket Queens", C_CORAL)]),
    (250.7, 256.2, "Pot odds: two hundred into six hundred equals thirty-three point three percent needed.", [("thirty-three point three percent", C_GOLD)]),
    (256.6, 261.8, "Your equity: nine spades plus three Aces plus three Kings. Fifteen outs — fifty-four percent!", [("fifty-four percent", C_CYAN)]),
    (262.2, 266.6, "Expected value: plus one hundred twenty-four dollars every single time. Snap call!", [("Snap call", C_MINT)]),
    (267.0, 273.5, "River Jack of Spades — Nut Flush! Play the math, never the fear.", [("Nut Flush!", C_MINT), ("Play the math", C_GOLD)]),
]

SFX_EVENTS = [
    (0.0, "whoosh", 0.7), (30.0, "whoosh", 0.7), (70.0, "whoosh", 0.7),
    (115.0, "whoosh", 0.7), (165.0, "whoosh", 0.7), (210.0, "whoosh", 0.7), (245.0, "whoosh", 0.8),
    (4.65, "card_snap", 0.8), (4.90, "card_snap", 0.8), (6.55, "card_snap", 0.8),
    (9.95, "card_snap", 0.85), (10.45, "card_snap", 0.85), (10.95, "card_snap", 0.85),
    (16.6, "chip_clink", 0.85), (25.5, "pop", 0.9),
    (30.4, "chip_clink", 0.75), (35.8, "chip_clink", 0.75), (41.6, "error_buzz", 0.85),
    (48.6, "chip_clink", 0.8), (54.6, "chime_win", 0.65),
    (58.0, "pop", 0.6), (59.5, "pop", 0.6), (61.0, "pop", 0.6), (62.5, "pop", 0.6), (64.0, "pop", 0.6),
    *[(82.6 + i * 0.60, "tick", 0.55) for i in range(9)],
    (90.6, "pop", 0.75), (97.6, "pop", 0.75),
    *[(103.6 + i * 0.45, "tick", 0.35) for i in range(18)],
    (112.5, "chime_win", 0.6),
    (115.5, "error_buzz", 0.75), (136.6, "chime_win", 0.75), (144.2, "pop", 0.65), (156.0, "chime_win", 0.55),
    (179.0, "pop", 0.75), (187.0, "pop", 0.8), (195.0, "pop", 0.85), (201.0, "chime_win", 0.55),
    (213.2, "pop", 0.65), (225.0, "whoosh", 0.5), (234.0, "pop", 0.7),
    (250.5, "pop", 0.85), (256.5, "pop", 0.85), (262.0, "pop", 0.9), (263.2, "pop", 0.95),
    (263.5, "riser", 0.85), (264.1, "card_snap", 0.9), (267.1, "card_snap", 1.0),
    (267.25, "chime_win", 1.0), (267.5, "chip_clink", 0.95),
]

def build_sfx_bank():
    bank = {}
    rng = np.random.default_rng(77)

    dur = 0.11; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    hp = np.diff(rng.normal(0, 1, n), prepend=0)
    env = np.exp(-t * 58.0) * (1 - np.exp(-t * 850))
    thud = np.sin(2 * np.pi * 165 * t * np.exp(-t * 18)) * np.exp(-t * 45) * 0.45
    bank["card_snap"] = np.clip((hp * env * 0.34 + thud) * 0.85, -0.95, 0.95)

    dur = 0.25; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    sig = np.zeros(n)
    for ds, amp in [(0.0, 1.0), (0.045, 0.65), (0.090, 0.42)]:
        tt = np.maximum(0, t - ds); m = (t >= ds).astype(np.float32)
        sig += (np.sin(2*np.pi*3120*tt)*0.45 + np.sin(2*np.pi*4680*tt)*0.35 + np.sin(2*np.pi*6450*tt)*0.20) * np.exp(-tt*34.0) * m * amp
    bank["chip_clink"] = np.clip(sig * 0.50, -0.95, 0.95)

    dur = 0.42; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    lp = np.convolve(rng.normal(0, 1, n), np.ones(45)/45.0, mode="same")
    env = np.sin(np.pi * (t / dur)) ** 1.4
    sub = np.sin(2 * np.pi * (140 - 80 * (t / dur)) * t) * 0.22
    bank["whoosh"] = np.clip((lp * 0.9 + sub) * env * 0.55, -0.95, 0.95)

    dur = 0.075; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    ph = 2 * np.pi * np.cumsum(320 + 380 * (t / dur)) / SR
    bank["pop"] = np.clip(np.sin(ph) * np.exp(-t * 48.0) * (1 - np.exp(-t * 900)) * 0.55, -0.95, 0.95)

    dur = 0.035; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    bank["tick"] = np.clip((np.sin(2*np.pi*2100*t)*0.6 + np.sin(2*np.pi*4200*t)*0.3) * np.exp(-t*120.0) * 0.45, -0.95, 0.95)

    dur = 0.28; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    pulse = ((t < 0.11) | ((t >= 0.14) & (t < 0.26))).astype(np.float32)
    buzz = (np.sin(2*np.pi*115*t) + 0.5*np.sin(2*np.pi*172*t) + 0.3*np.sin(2*np.pi*230*t)) * pulse * np.exp(-t*5.5)
    bank["error_buzz"] = np.clip(buzz * 0.36, -0.95, 0.95)

    dur = 1.05; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    sig = np.zeros(n)
    for i, freq in enumerate([523.25, 659.25, 783.99, 987.77, 1174.66]):
        st = i * 0.045; tt = np.maximum(0, t - st); m = (t >= st).astype(np.float32)
        sig += (np.sin(2*np.pi*freq*tt) + 0.22*np.sin(2*np.pi*freq*2*tt)) * np.exp(-tt*3.5) * (1 - np.exp(-tt*140)) * m
    bank["chime_win"] = np.clip(sig * 0.24, -0.95, 0.95)

    dur = 1.4; n = int(SR * dur); t = np.linspace(0, dur, n, False)
    ph = 2 * np.pi * np.cumsum(95 + 340 * ((t / dur) ** 2)) / SR
    shimmer = np.convolve(rng.normal(0, 1, n), np.ones(25)/25.0, mode="same")
    bank["riser"] = np.clip((np.sin(ph) * 0.35 + shimmer * 0.30) * ((t / dur) ** 1.8) * 0.55, -0.95, 0.95)
    return bank

def read_wav_mono_44k(path):
    with wave.open(path, "rb") as wf:
        ch, sw, rate, raw = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.int8).astype(np.float32) / (32768.0 if sw == 2 else 128.0)
    if ch > 1: data = data.reshape(-1, ch).mean(axis=1)
    if rate != SR:
        data = np.interp(np.linspace(0, len(data)-1, int(len(data)*SR/rate)), np.arange(len(data)), data)
    return data.astype(np.float32)

def write_stereo_wav(path, left, right):
    l_i = np.clip(np.tanh(left) * 32767.0, -32767, 32767).astype(np.int16)
    r_i = np.clip(np.tanh(right) * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
        wf.writeframes(np.column_stack([l_i, r_i]).ravel().tobytes())

def synthesize_audio_tracks(out_dir, use_mac_tts=True, voice_name=None):
    n_samples = int(TOTAL_DURATION * SR)
    t_all = np.linspace(0, TOTAL_DURATION, n_samples, False, dtype=np.float32)
    bed = (np.sin(2*np.pi*65.41*t_all)*0.55 + np.sin(2*np.pi*98.00*t_all)*0.35 + np.sin(2*np.pi*130.81*t_all)*0.15) * 0.032

    duck = np.ones(n_samples, dtype=np.float32)
    for st, en, _, _ in NARRATION_CUES:
        duck[max(0, int((st-0.15)*SR)):min(n_samples, int((en+0.15)*SR))] = 0.42
    duck = np.convolve(duck, np.ones(2205)/2205.0, mode="same")

    sfx_l, sfx_r = bed * duck, bed * duck
    bank = build_sfx_bank()
    for ts, name, gain in SFX_EVENTS:
        w = bank.get(name)
        if w is None: continue
        idx = int(ts * SR); end = min(n_samples, idx + len(w))
        if end > idx:
            seg = w[:end-idx] * gain
            sfx_l[idx:end] += seg * 0.96
            sfx_r[idx:end] += seg * 1.00

    sfx_only_path = os.path.join(out_dir, "poker_sfx_only.wav")
    write_stereo_wav(sfx_only_path, sfx_l, sfx_r)

    if not use_mac_tts:
        return sfx_only_path, None

    tts_track = np.zeros(n_samples, dtype=np.float32)
    tmp_dir = os.path.join(out_dir, "_tts_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    has_af = shutil.which("afconvert") is not None
    has_ff = shutil.which("ffmpeg") is not None

    print("Synthesizing Mac `say` TTS cues...")
    for idx, (st, en, text, _) in enumerate(NARRATION_CUES):
        slot_dur = (en - st) - 0.05
        aiff_p, wav_p = os.path.join(tmp_dir, f"c_{idx:02d}.aiff"), os.path.join(tmp_dir, f"c_{idx:02d}.wav")
        rate_wpm = 178
        for attempt in range(2):
            cmd = ["say", "-r", str(rate_wpm), "-o", aiff_p]
            if voice_name: cmd.extend(["-v", voice_name])
            cmd.append(text)
            subprocess.run(cmd, check=True)
            if has_af:
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@44100", aiff_p, wav_p], check=True)
            elif has_ff:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", aiff_p, "-ar", "44100", "-ac", "1", wav_p], check=True)
            else:
                raise RuntimeError("Need macOS `afconvert` or `ffmpeg` to read `say` audio.")
            pcm = read_wav_mono_44k(wav_p)
            dur = len(pcm) / SR
            if dur <= slot_dur or attempt == 1: break
            rate_wpm = min(255, int(rate_wpm * (dur / slot_dur) * 1.04))

        s0 = int(st * SR)
        ml = min(len(pcm), n_samples - s0, int((slot_dur + 0.05) * SR))
        if ml > 0: tts_track[s0:s0+ml] += pcm[:ml] * 0.92

    shutil.rmtree(tmp_dir, ignore_errors=True)
    master_path = os.path.join(out_dir, "poker_master_mix.wav")
    write_stereo_wav(master_path, sfx_l * 0.85 + tts_track, sfx_r * 0.85 + tts_track)
    return sfx_only_path, master_path

def export_srt_and_script(out_dir):
    def fmt_ts(sec):
        h, m, s = int(sec // 3600), int((sec % 3600) // 60), int(sec % 60)
        return f"{h:02d}:{m:02d}:{s:02d},{int(round((sec-int(sec))*1000)):03d}"
    srt_p, txt_p = os.path.join(out_dir, "poker_captions.srt"), os.path.join(out_dir, "narration_script.txt")
    with open(srt_p, "w", encoding="utf-8") as fs, open(txt_p, "w", encoding="utf-8") as ft:
        for i, (st, en, text, _) in enumerate(NARRATION_CUES, 1):
            fs.write(f"{i}\n{fmt_ts(st)} --> {fmt_ts(en)}\n{text}\n\n")
            ft.write(f"[{st:05.1f}s - {en:05.1f}s] {text}\n")
    return srt_p, txt_p

def find_font(bold=True, mono=False):
    if mono:
        cands = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf",
                 "/Library/Fonts/Courier New Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"]
    elif bold:
        cands = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/SFNS.ttf",
                 "/System/Library/Fonts/HelveticaNeue.ttc", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
    else:
        cands = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/SFNS.ttf",
                 "/System/Library/Fonts/HelveticaNeue.ttc", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    for p in cands:
        if os.path.exists(p): return p
    return None

FONT_BOLD, FONT_REG, FONT_MONO = find_font(True, False), find_font(False, False), find_font(True, True)
_FONT_CACHE = {}
def get_font(path, size):
    key = (path, max(8, int(size)))
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, key[1]) if path else ImageFont.load_default()
    return _FONT_CACHE[key]

def clamp01(x): return max(0.0, min(1.0, float(x)))
def ease_out_cubic(x): x = clamp01(x); return 1.0 - (1.0 - x) ** 3
def ease_out_back(x):
    x = clamp01(x); c1 = 1.70158; c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)
def ease_in_out(x): x = clamp01(x); return x * x * (3.0 - 2.0 * x)

def build_base_bg():
    y, x = np.linspace(0, 1, H)[:, None], np.linspace(0, 1, W)[None, :]
    glow = np.clip(1.0 - np.sqrt(((x - 0.5)*1.3)**2 + (y - 0.45)**2)*1.15, 0, 1)**1.8
    g2 = np.clip(1.0 - np.sqrt(((x - 0.16)*1.4)**2 + (y - 0.22)**2)*1.7, 0, 1)**2
    g3 = np.clip(1.0 - np.sqrt(((x - 0.84)*1.4)**2 + (y - 0.78)**2)*1.7, 0, 1)**2
    frame = np.zeros((H, W, 3), dtype=np.float32)
    frame[:, :, 0] = 9  + glow*12 + g2*4  + g3*22
    frame[:, :, 1] = 11 + glow*16 + g2*18 + g3*8
    frame[:, :, 2] = 16 + glow*26 + g2*24 + g3*28
    img = np.clip(frame, 0, 255).astype(np.uint8)
    yy, xx = np.meshgrid(np.arange(45, H, 64), np.arange(45, W, 64))
    img[yy, xx] = np.clip(img[yy, xx].astype(np.int16) + np.array([12, 16, 22]), 0, 255).astype(np.uint8)
    return img

BASE_BG = build_base_bg()
_RNG_P = np.random.default_rng(101)
PARTICLES = [(_RNG_P.uniform(0, W), _RNG_P.uniform(0, H), _RNG_P.uniform(8, 22), _RNG_P.uniform(-10, 10),
              int(_RNG_P.choice([2, 3, 4])), [C_CYAN, C_MINT, C_GOLD, C_VIOLET][i % 4]) for i in range(24)]

def make_animated_bg(t):
    img = BASE_BG.copy()
    for x0, y0, vy, vx, rad, col in PARTICLES:
        cv2.circle(img, (int((x0 + vx*t) % W), int((y0 - vy*t) % H)), rad,
                   (int(col[0]*0.32), int(col[1]*0.32), int(col[2]*0.32)), -1, cv2.LINE_AA)
    return img

_PANEL_CACHE = {}
def draw_glass_panel(img, x, y, w, h, r=24, fill=(18, 24, 36), alpha=0.84, border_color=(60, 76, 95), glow_color=None, glow_strength=0.26):
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(r)
    if w <= 6 or h <= 6: return
    pad = 28
    key = (w, h, r, tuple(fill), round(alpha, 2), tuple(border_color) if border_color else None, tuple(glow_color) if glow_color else None, round(glow_strength, 2))
    if key not in _PANEL_CACHE:
        ss_w, ss_h, ss_r = w*2, h*2, min(r*2, w, h)
        pm = Image.new("L", (ss_w, ss_h), 0); ImageDraw.Draw(pm).rounded_rectangle([0, 0, ss_w-1, ss_h-1], radius=ss_r, fill=255)
        mask_f = np.array(pm.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        pb = Image.new("L", (ss_w, ss_h), 0); ImageDraw.Draw(pb).rounded_rectangle([1, 1, ss_w-2, ss_h-2], radius=ss_r, outline=255, width=4)
        border_f = np.array(pb.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        sh = np.zeros((h + pad*2, w + pad*2), dtype=np.float32); sh[pad:pad+h, pad:pad+w] = mask_f
        sh = cv2.GaussianBlur(sh, (35, 35), 11)
        body = np.clip(np.array(fill, dtype=np.float32)[None, None, :] * np.linspace(1.18, 0.88, h)[:, None, None].astype(np.float32), 0, 255)
        sub_m = mask_f[:, :, None] * alpha
        if border_color is not None:
            sub_b = border_f[:, :, None] * 0.85
            b_col = np.clip(np.array(border_color, dtype=np.float32)[None, None, :] * np.linspace(1.35, 0.75, h)[:, None, None].astype(np.float32), 0, 255)
            premul = body * sub_m * (1.0 - sub_b) + b_col * sub_b
            inv_a = (1.0 - sub_m) * (1.0 - sub_b)
        else:
            premul, inv_a = body * sub_m, 1.0 - sub_m
        sh_inv = (1.0 - sh[:, :, None] * 0.52).astype(np.float32)
        glow_add = None if glow_color is None else (sh[:, :, None] * glow_strength * np.array(glow_color, dtype=np.float32)[None, None, :])
        _PANEL_CACHE[key] = (sh_inv, glow_add, premul.astype(np.float32), inv_a.astype(np.float32))

    sh_inv, glow_add, premul, inv_a = _PANEL_CACHE[key]
    sx0, sy0 = x + 6 - pad, y + 12 - pad
    cx0, cy0, cx1, cy1 = max(0, sx0), max(0, sy0), min(W, sx0+w+pad*2), min(H, sy0+h+pad*2)
    if cx1 > cx0 and cy1 > cy0:
        img[cy0:cy1, cx0:cx1] = (img[cy0:cy1, cx0:cx1] * sh_inv[cy0-sy0:cy1-sy0, cx0-sx0:cx1-sx0]).astype(np.uint8)
    if glow_add is not None:
        gx0, gy0 = x - pad, y - pad
        cx0, cy0, cx1, cy1 = max(0, gx0), max(0, gy0), min(W, x+w+pad), min(H, y+h+pad)
        if cx1 > cx0 and cy1 > cy0:
            img[cy0:cy1, cx0:cx1] = np.clip(img[cy0:cy1, cx0:cx1].astype(np.float32) + glow_add[cy0-gy0:cy1-gy0, cx0-gx0:cx1-gx0], 0, 255).astype(np.uint8)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x+w), min(H, y+h)
    if x1 > x0 and y1 > y0:
        sy, sx, ey, ex = y0-y, x0-x, y1-y, x1-x
        img[y0:y1, x0:x1] = np.clip(img[y0:y1, x0:x1].astype(np.float32)*inv_a[sy:ey, sx:ex] + premul[sy:ey, sx:ex], 0, 255).astype(np.uint8)

_SUIT_CACHE = {}
def get_suit_rgba(size, suit, color_rgb):
    key = (int(size), suit, tuple(color_rgb))
    if key in _SUIT_CACHE: return _SUIT_CACHE[key]
    ss = max(32, int(size * 3)); pil = Image.new("RGBA", (ss, ss), (0, 0, 0, 0)); draw = ImageDraw.Draw(pil)
    col, m = (*color_rgb, 255), ss / 2.0
    if suit == 'd':
        draw.polygon([(m, ss*0.07), (ss*0.86, m), (m, ss*0.93), (ss*0.14, m)], fill=col)
    elif suit == 'h':
        ts = np.linspace(0, 2*np.pi, 160)
        xs = 16.0*(np.sin(ts)**3); ys = -(13.0*np.cos(ts)-5.0*np.cos(2*ts)-2.0*np.cos(3*ts)-np.cos(4*ts))
        xs = (xs-xs.min())/(xs.max()-xs.min())*(ss*0.84)+ss*0.08; ys = (ys-ys.min())/(ys.max()-ys.min())*(ss*0.80)+ss*0.10
        draw.polygon(list(zip(xs.tolist(), ys.tolist())), fill=col)
    elif suit == 's':
        ts = np.linspace(0, 2*np.pi, 160)
        xs = 16.0*(np.sin(ts)**3); ys = (13.0*np.cos(ts)-5.0*np.cos(2*ts)-2.0*np.cos(3*ts)-np.cos(4*ts))
        xs = (xs-xs.min())/(xs.max()-xs.min())*(ss*0.80)+ss*0.10; ys = (ys-ys.min())/(ys.max()-ys.min())*(ss*0.68)+ss*0.07
        draw.polygon(list(zip(xs.tolist(), ys.tolist())), fill=col)
        draw.polygon([(m-ss*0.05, ss*0.58), (m+ss*0.05, ss*0.58), (m+ss*0.16, ss*0.92), (m-ss*0.16, ss*0.92)], fill=col)
    elif suit == 'c':
        r = ss * 0.21
        for cx, cy in [(m, ss*0.28), (ss*0.29, ss*0.56), (ss*0.71, ss*0.56)]: draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=col)
        draw.ellipse([m-ss*0.15, ss*0.35, m+ss*0.15, ss*0.65], fill=col)
        draw.polygon([(m-ss*0.05, ss*0.55), (m+ss*0.05, ss*0.55), (m+ss*0.16, ss*0.92), (m-ss*0.16, ss*0.92)], fill=col)
    arr = np.array(pil.resize((int(size), int(size)), Image.Resampling.LANCZOS))
    _SUIT_CACHE[key] = arr; return arr

def paste_rgba(canvas, rgba, cx, cy):
    h, w = rgba.shape[:2]; x0, y0 = int(cx - w//2), int(cy - h//2)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(canvas.shape[1], x0+w), min(canvas.shape[0], y0+h)
    if cx1 <= cx0 or cy1 <= cy0: return
    sub = rgba[cy0-y0:cy1-y0, cx0-x0:cx1-x0]; a = sub[:, :, 3:4].astype(np.float32) / 255.0
    canvas[cy0:cy1, cx0:cx1] = np.clip(canvas[cy0:cy1, cx0:cx1].astype(np.float32)*(1.0-a) + sub[:, :, :3].astype(np.float32)*a, 0, 255).astype(np.uint8)

_CARD_BASE_CACHE, _CARD_MASK_CACHE = {}, {}
def get_card_face(w, h, code, back=False, dimmed=False):
    key = (int(w), int(h), 'BACK' if back else code, dimmed)
    if key in _CARD_BASE_CACHE: return _CARD_BASE_CACHE[key]
    w, h = int(w), int(h); card = np.zeros((h, w, 3), dtype=np.uint8)
    if back:
        card[:] = (20, 26, 44); cv2.rectangle(card, (9, 9), (w-9, h-9), (210, 145, 30), 2, cv2.LINE_AA)
        for yy in range(18, h-9, 20):
            for xx in range(18, w-9, 20): cv2.circle(card, (xx, yy), 2, (58, 76, 105), -1, cv2.LINE_AA)
    else:
        card[:] = np.linspace(253, 232, h)[:, None, None].astype(np.uint8)
        rank, suit = ('10' if code[0] == 'T' else code[0]), code[1]
        scol = (225, 30, 55) if suit in ('h', 'd') else (18, 24, 36)
        pil_c = Image.fromarray(card)
        ImageDraw.Draw(pil_c).text((int(w*0.13), int(h*0.06)), rank, font=get_font(FONT_BOLD, max(12, int(h*0.21))), fill=scol, anchor="lt")
        card = np.array(pil_c)
        paste_rgba(card, get_suit_rgba(max(14, int(h*0.14)), suit, scol), int(w*0.23), int(h*0.35))
        paste_rgba(card, get_suit_rgba(max(22, int(h*0.39)), suit, scol), int(w*0.55), int(h*0.64))
    if dimmed: card = (card.astype(np.float32)*0.42).astype(np.uint8)
    _CARD_BASE_CACHE[key] = card; return card

def draw_playing_card(img, cx, cy, w, h, code, glow_color=None, flip_scale=1.0, dimmed=False):
    if abs(flip_scale) < 0.04: return
    cw, ch, r = max(8, int(w * abs(flip_scale))), int(h), max(5, int(14 * abs(flip_scale)))
    mkey = (cw, ch, r)
    if mkey not in _CARD_MASK_CACHE:
        pm = Image.new("L", (cw*2, ch*2), 0); ImageDraw.Draw(pm).rounded_rectangle([0, 0, cw*2-1, ch*2-1], radius=r*2, fill=255)
        mask_f = np.array(pm.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        pb = Image.new("L", (cw*2, ch*2), 0); ImageDraw.Draw(pb).rounded_rectangle([2, 2, cw*2-3, ch*2-3], radius=r*2, outline=255, width=6)
        bf = np.array(pb.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        sh = np.zeros((ch+48, cw+48), dtype=np.float32); sh[24:24+ch, 24:24+cw] = mask_f
        _CARD_MASK_CACHE[mkey] = (mask_f, bf, cv2.GaussianBlur(sh, (33, 33), 10))
    mask_f, bf, sh = _CARD_MASK_CACHE[mkey]
    base_face = get_card_face(w, h, code, back=(flip_scale < 0), dimmed=dimmed)
    card = base_face if cw == w else cv2.resize(base_face, (cw, ch), interpolation=cv2.INTER_AREA)
    x0, y0 = int(cx - cw//2), int(cy - ch//2)
    if glow_color is not None:
        gx0, gy0 = x0 - 24, y0 - 24
        cx0, cy0, cx1, cy1 = max(0, gx0), max(0, gy0), min(W, gx0+cw+48), min(H, gy0+ch+48)
        if cx1 > cx0 and cy1 > cy0:
            sg = sh[cy0-gy0:cy1-gy0, cx0-gx0:cx1-gx0][:, :, None] * 0.45
            img[cy0:cy1, cx0:cx1] = np.clip(img[cy0:cy1, cx0:cx1].astype(np.float32) + np.array(glow_color, np.float32)*sg, 0, 255).astype(np.uint8)
    sx0, sy0 = x0 + 6 - 24, y0 + 10 - 24
    cx0, cy0, cx1, cy1 = max(0, sx0), max(0, sy0), min(W, sx0+cw+48), min(H, sy0+ch+48)
    if cx1 > cx0 and cy1 > cy0:
        ss = sh[cy0-sy0:cy1-sy0, cx0-sx0:cx1-sx0][:, :, None] * 0.48
        img[cy0:cy1, cx0:cx1] = (img[cy0:cy1, cx0:cx1].astype(np.float32)*(1.0-ss)).astype(np.uint8)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x0+cw), min(H, y0+ch)
    if cx1 > cx0 and cy1 > cy0:
        sy, sx, ey, ex = cy0-y0, cx0-x0, cy1-y0, cx1-x0
        sub_m = mask_f[sy:ey, sx:ex][:, :, None]
        out = img[cy0:cy1, cx0:cx1].astype(np.float32)*(1.0-sub_m) + card[sy:ey, sx:ex].astype(np.float32)*sub_m
        if glow_color is not None:
            bsub = bf[sy:ey, sx:ex][:, :, None]; out = out*(1.0-bsub) + np.array(glow_color, np.float32)*bsub
        img[cy0:cy1, cx0:cx1] = np.clip(out, 0, 255).astype(np.uint8)

def draw_chip_stack(img, texts, cx, cy, count=6, color_rgb=C_GOLD, label=None):
    rx, ry = 36, 12; dark = tuple(max(0, int(c*0.62)) for c in color_rgb)
    for i in range(count):
        y = int(cy - i * 8)
        cv2.ellipse(img, (int(cx), y+3), (rx, ry), 0, 0, 360, (10, 12, 18), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(cx), y+2), (rx, ry), 0, 0, 360, dark, -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(cx), y), (rx, ry), 0, 0, 360, color_rgb, -1, cv2.LINE_AA)
        for ang in [25, 115, 205, 295]: cv2.ellipse(img, (int(cx), y), (rx-1, ry-1), 0, ang-12, ang+12, C_WHITE, 3, cv2.LINE_AA)
        cv2.ellipse(img, (int(cx), y), (rx-12, ry-4), 0, 0, 360, dark, 1, cv2.LINE_AA)
    if label: texts.append((cx, cy + 28, label, 20, C_WHITE, True, True, "mm"))

def draw_bezier_curve(img, p0, p1, p2, p3, color, thickness=4, progress=1.0, orb_phase=None):
    ts = np.linspace(0, clamp01(progress), 60)
    if len(ts) < 2: return
    pts = [(int(((1-t)**3)*p0[0] + 3*((1-t)**2)*t*p1[0] + 3*(1-t)*(t**2)*p2[0] + (t**3)*p3[0]),
            int(((1-t)**3)*p0[1] + 3*((1-t)**2)*t*p1[1] + 3*(1-t)*(t**2)*p2[1] + (t**3)*p3[1])) for t in ts]
    cv2.polylines(img, [np.array(pts, np.int32)], False, color, thickness, cv2.LINE_AA)
    if orb_phase is not None and progress > 0.2:
        ot = (orb_phase % 1.0) * clamp01(progress); u = 1.0 - ot
        ox = int((u**3)*p0[0] + 3*(u**2)*ot*p1[0] + 3*u*(ot**2)*p2[0] + (ot**3)*p3[0])
        oy = int((u**3)*p0[1] + 3*(u**2)*ot*p1[1] + 3*u*(ot**2)*p2[1] + (ot**3)*p3[1])
        cv2.circle(img, (ox, oy), 9, color, -1, cv2.LINE_AA); cv2.circle(img, (ox, oy), 5, C_WHITE, -1, cv2.LINE_AA)

def draw_header_bar(img, texts, act_idx, act_title, progress_01):
    draw_glass_panel(img, 55, 32, 1810, 62, r=18, fill=(15, 20, 30), alpha=0.88, border_color=(52, 66, 82))
    seg_x0, seg_w, seg_y, n_acts, gap = 80, 1760, 84, 7, 8
    sw = (seg_w - gap*(n_acts-1)) // n_acts
    for i in range(n_acts):
        sx = seg_x0 + i*(sw + gap)
        cv2.rectangle(img, (sx, seg_y), (sx+sw, seg_y+4), (36, 45, 58), -1)
        if i < act_idx - 1: cv2.rectangle(img, (sx, seg_y), (sx+sw, seg_y+4), C_CYAN, -1)
        elif i == act_idx - 1: cv2.rectangle(img, (sx, seg_y), (sx+max(6, int(sw*clamp01(progress_01))), seg_y+4), C_GOLD, -1)
    texts.append((85, 58, f"0{act_idx}  {act_title}", 23, C_CYAN, True, True, "lm"))
    texts.append((1835, 58, "POKER MATH VISUALIZED", 19, C_MUTED, False, True, "rm"))

def build_caption_segments(text, keywords):
    if not keywords: return [(text, C_WHITE)]
    spans, lt = [], text.lower()
    for kw, col in keywords:
        idx = lt.find(kw.lower())
        if idx >= 0: spans.append((idx, idx + len(kw), col))
    spans.sort(); segs, cur = [], 0
    for st, en, col in spans:
        if st < cur: continue
        if st > cur: segs.append((text[cur:st], C_WHITE))
        segs.append((text[st:en], col)); cur = en
    if cur < len(text): segs.append((text[cur:], C_WHITE))
    return segs

def prepare_caption(img, text, keywords):
    if not text: return []
    segments = build_caption_segments(text, keywords)
    fnt = get_font(FONT_BOLD, 28); dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    full_str = "".join(s for s, _ in segments)
    lines = [segments]
    if dummy.textbbox((0, 0), full_str, font=fnt)[2] > 1580:
        mid = len(full_str) // 2; sp = full_str.rfind(" ", 0, mid + 14)
        if sp <= 0: sp = full_str.find(" ", mid)
        if sp > 0:
            l1, l2, acc = [], [], 0
            for txt, col in segments:
                end = acc + len(txt)
                if end <= sp: l1.append((txt, col))
                elif acc >= sp: l2.append((txt.lstrip() if not l2 else txt, col))
                else:
                    cut = sp - acc; l1.append((txt[:cut], col))
                    rem = txt[cut:].lstrip()
                    if rem: l2.append((rem, col))
                acc = end
            lines = [l1, l2]
    lws = [dummy.textbbox((0, 0), "".join(t for t, _ in ln), font=fnt)[2] for ln in lines]
    pill_w, pill_h = min(1760, max(720, max(lws) + 100)), (74 if len(lines) == 1 else 112)
    px, py = (W - pill_w)//2, 1044 - pill_h
    draw_glass_panel(img, px, py, pill_w, pill_h, r=22, fill=(10, 14, 22), alpha=0.92, border_color=(70, 88, 105))
    cap_draws = []
    for li, (ln, lw) in enumerate(zip(lines, lws)):
        cx, cy = (W - lw)//2, py + (pill_h//2 if len(lines) == 1 else (36 + li*40))
        for txt, col in ln:
            cap_draws.append((cx, cy, txt, col, fnt))
            cx += dummy.textbbox((0, 0), txt, font=fnt)[2]
    return cap_draws

def render_all_text_once(img, texts, cap_draws):
    if not texts and not cap_draws: return img
    pil_img = Image.fromarray(img); draw = ImageDraw.Draw(pil_img)
    for x, y, txt, size, col_rgb, bold, mono, anchor in texts:
        fpath = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
        draw.text((x, y), txt, font=get_font(fpath, size), fill=col_rgb, anchor=anchor)
    for cx, cy, txt, col_rgb, fnt in cap_draws:
        draw.text((cx, cy), txt, font=fnt, fill=col_rgb, anchor="lm")
    return np.array(pil_img)

_MC_RNG = np.random.default_rng(42)
MC_CUM = np.cumsum(_MC_RNG.random(600) < 0.350) / np.arange(1, 601)
_BR_RNG = np.random.default_rng(7)
BR_N = 400
_ev_p = np.where(_BR_RNG.random(BR_N) < 0.541, 400.0, -200.0); _ev_p[:32] = np.where(_BR_RNG.random(32) < 0.34, 400.0, -200.0)
BANK_PLUS = np.cumsum(_ev_p) * (1000.0 / BR_N)
_ev_m = np.where(_BR_RNG.random(BR_N) < 0.28, 300.0, -180.0); _ev_m[:26] = 300.0
BANK_MINUS = np.cumsum(_ev_m) * (1000.0 / BR_N)

def render_act1(img, texts, t, lt):
    draw_header_bar(img, texts, 1, "THE IMPOSSIBLE SPOT", lt / 30.0)
    if lt < 3.6:
        p = ease_out_back(lt / 0.85); pw = int(1240 * min(1.0, p))
        draw_glass_panel(img, (W-pw)//2, 340, pw, 320, r=32, fill=(16, 22, 34), border_color=C_CYAN, glow_color=C_CYAN, glow_strength=0.30)
        if p > 0.5:
            texts += [(W//2, 435, "THE HIDDEN MATH", 72, C_WHITE, True, False, "mm"),
                      (W//2, 520, "THAT CONTROLS EVERY POKER HAND", 42, C_CYAN, True, False, "mm"),
                      (W//2, 595, "4 VISUAL ENGINES  •  POT ODDS  •  OUTS  •  +EV  •  GTO RANGES", 22, C_GOLD, True, True, "mm")]
        return
    tp = ease_out_cubic((lt - 3.6) / 0.8); rx, ry = int(600 * tp), int(245 * tp)
    if rx > 10:
        cv2.ellipse(img, (960, 485), (rx, ry), 0, 0, 360, (22, 34, 46), -1, cv2.LINE_AA)
        cv2.ellipse(img, (960, 485), (rx, ry), 0, 0, 360, (48, 95, 110), 3, cv2.LINE_AA)
        cv2.ellipse(img, (960, 485), (max(1, rx-22), max(1, ry-18)), 0, 0, 360, (34, 52, 66), 1, cv2.LINE_AA)
    if lt >= 4.5:
        fp1, fp2 = ease_out_cubic((lt-4.5)/0.55), ease_out_cubic((lt-4.75)/0.55)
        draw_playing_card(img, 888, 765, 130, 184, 'As', glow_color=C_CYAN if fp1>0.5 else None, flip_scale=-math.cos(math.pi*fp1))
        draw_playing_card(img, 1032, 765, 130, 184, 'Ks', glow_color=C_CYAN if fp2>0.5 else None, flip_scale=-math.cos(math.pi*fp2))
    if lt >= 6.4:
        vp = ease_out_cubic((lt-6.4)/0.55); vf = -math.cos(math.pi*vp)
        draw_playing_card(img, 900, 215, 108, 152, 'Qh', glow_color=C_CORAL if vp>0.5 else None, flip_scale=vf)
        draw_playing_card(img, 1020, 215, 108, 152, 'Qc', glow_color=C_CORAL if vp>0.5 else None, flip_scale=vf)
    for idx, (c, delay) in enumerate([('9s', 9.8), ('7d', 10.3), ('2s', 10.8)]):
        if lt >= delay:
            fp = ease_out_cubic((lt-delay)/0.45)
            draw_playing_card(img, 690+idx*145, 470, 122, 172, c, glow_color=C_GOLD if (fp>0.5 and c.endswith('s')) else None, flip_scale=-math.cos(math.pi*fp))
    if lt >= 9.8:
        draw_playing_card(img, 690+3*145, 470, 122, 172, '4c', flip_scale=-1.0)
        draw_playing_card(img, 690+4*145, 470, 122, 172, 'Js', flip_scale=-1.0)
    if lt >= 14.5:
        lp = ease_out_cubic((lt-14.5)/0.5); px = int(65 - (1-lp)*420)
        draw_glass_panel(img, px, 305, 380, 285, r=24, border_color=(75, 88, 100), glow_color=C_GOLD, glow_strength=0.20)
        sp = ease_out_cubic((lt-16.5)/0.8)
        texts += [(px+190, 355, "TOTAL POT", 20, C_MUTED, True, True, "mm"),
                  (px+190, 422, f"${int(200+200*sp)}", 68, C_GOLD, True, False, "mm"),
                  (px+190, 502, "Pot: $200  +  Villain Bet: $200", 20, C_WHITE, False, False, "mm"),
                  (px+190, 546, "To Call: $200 ALL-IN", 23, C_CORAL, True, False, "mm")]
        draw_chip_stack(img, texts, px+190, 680, max(2, int(6*lp)), C_GOLD, "$200 POT")
        if sp > 0.1: draw_chip_stack(img, texts, int(540 + 220*(1-sp)), 300, 6, C_CORAL, "$200 SHOVE")
    if lt >= 18.0:
        rp = ease_out_cubic((lt-18.0)/0.5); rx_p = int(1475 + (1-rp)*420); twist = lt >= 25.5
        bcol = C_MINT if twist else C_CORAL
        draw_glass_panel(img, rx_p, 290, 385, 330, r=24, border_color=bcol, glow_color=bcol, glow_strength=0.28)
        texts += [(rx_p+192, 338, "YOUR HAND", 20, C_MUTED, True, True, "mm"),
                  (rx_p+192, 392, "ACE-HIGH", 44, C_CYAN, True, False, "mm"),
                  (rx_p+192, 446, "vs Pocket Queens", 22, C_CORAL, True, False, "mm")]
        if twist:
            texts += [(rx_p+192, 515, "ACTUALLY:", 20, C_GOLD, True, True, "mm"),
                      (rx_p+192, 565, "YOU ARE FAVORED!", 28, C_MINT, True, False, "mm")]
        else:
            texts.append((rx_p+192, 505, "CALL  or  FOLD ?", 32, C_WHITE, True, False, "mm"))
            rem = max(0.0, 1.0 - (lt-18.0)/7.5)
            cv2.circle(img, (rx_p+192, 568), 28, (40, 48, 60), 6, cv2.LINE_AA)
            cv2.ellipse(img, (rx_p+192, 568), (28, 28), -90, 0, int(360*rem), C_CORAL, 6, cv2.LINE_AA)

def render_act2(img, texts, t, lt):
    draw_header_bar(img, texts, 2, "POT ODDS: THE HIDDEN PRICE TAG", lt / 40.0)
    draw_glass_panel(img, 65, 130, 865, 795, r=28, border_color=(75, 86, 98), glow_color=C_GOLD, glow_strength=0.14)
    draw_glass_panel(img, 975, 130, 880, 795, r=28, border_color=(65, 105, 118), glow_color=C_CYAN, glow_strength=0.14)
    texts += [(110, 175, "HOW MUCH ARE YOU ACTUALLY PAYING?", 27, C_WHITE, True, False, "lm"),
              (110, 215, "Divide your Call by the TOTAL FINAL POT (not the old pot)", 20, C_MUTED, False, False, "lm")]
    p1, p2, p3 = ease_out_back(lt/1.5), ease_out_back((lt-5.5)/1.2), ease_out_back((lt-18.5)/1.2)
    if p1 > 0.05: draw_chip_stack(img, texts, 225, 385, max(1, int(7*min(1, p1))), C_GOLD, "$200 POT")
    if p2 > 0.05: texts.append((355, 360, "+", 44, C_WHITE, True, False, "mm")); draw_chip_stack(img, texts, 485, 385, max(1, int(5*min(1, p2))), C_CORAL, "+$100 BET")
    if p3 > 0.05: texts.append((615, 360, "+", 44, C_WHITE, True, False, "mm")); draw_chip_stack(img, texts, 745, 385, max(1, int(5*min(1, p3))), C_CYAN, "+$100 CALL")
    if lt >= 11.5:
        draw_glass_panel(img, 115, 650, 365, 225, r=20, fill=(42, 18, 28), border_color=C_CORAL, glow_color=C_CORAL, glow_strength=0.18)
        texts += [(297, 696, "COMMON TRAP", 20, C_CORAL, True, True, "mm"), (297, 756, "$100 / $200 = 50%", 28, C_WHITE, True, False, "mm"), (297, 810, "WRONG! Over-folds draws", 19, C_CORAL, True, False, "mm")]
    if lt >= 18.5:
        draw_glass_panel(img, 115, 485, 765, 130, r=22, fill=(18, 32, 46), border_color=C_CYAN, glow_color=C_CYAN, glow_strength=0.22)
        texts += [(497, 530, "REQUIRED EQUITY  =  $100  /  $400  =  25.0%", 25, C_CYAN, True, True, "mm"), (497, 580, "Final Pot = $200 (Middle) + $100 (Bet) + $100 (Your Call)", 20, C_WHITE, False, False, "mm")]
    if lt >= 24.5:
        draw_glass_panel(img, 515, 650, 365, 225, r=20, fill=(16, 42, 32), border_color=C_MINT, glow_color=C_MINT, glow_strength=0.22)
        texts += [(697, 696, "PRO MATH", 20, C_MINT, True, True, "mm"), (697, 756, "$100 / $400 = 25%", 28, C_WHITE, True, False, "mm"), (697, 810, "Instant price advantage!", 19, C_MINT, True, False, "mm")]
    texts += [(1020, 175, "THE BREAK-EVEN CHEAT SHEET", 27, C_WHITE, True, False, "lm"), (1020, 215, "Smaller bets give you a massive discount on draws", 20, C_MUTED, False, False, "lm")]
    for idx, (label, sub, frac, pct_str, col, t_on) in enumerate([("33% POT BET","$66 into $200",0.200,"20.0%",C_MINT,28.0),("50% POT BET","$100 into $200",0.250,"25.0%",C_CYAN,29.5),("75% POT BET","$150 into $200",0.300,"30.0%",C_GOLD,31.0),("100% POT BET","$200 into $200",0.333,"33.3%",C_CORAL,32.5),("200% OVERBET","$400 into $200",0.400,"40.0%",C_VIOLET,34.0)]):
        by = 282 + idx*124; bp = ease_out_cubic((lt-t_on)/1.2); hl = (idx==1 and lt>=32.0)
        draw_glass_panel(img, 1015, by, 800, 96, r=18, fill=(22,32,42) if hl else (20,24,34), border_color=col if hl else (58,66,78), glow_color=col if hl else None, glow_strength=0.22)
        bx, bw = 1325, 340; cv2.rectangle(img, (bx, by+38), (bx+bw, by+58), (34, 40, 50), -1)
        fw = int(bw*(frac/0.50)*bp)
        if fw > 0: cv2.rectangle(img, (bx, by+38), (bx+fw, by+58), col, -1)
        texts += [(1045, by+34, label, 22, col, True, True, "lm"), (1045, by+66, sub, 18, C_MUTED, False, False, "lm"), (1785, by+48, f"{frac*100*bp:.1f}%" if bp<0.99 else pct_str, 30, C_WHITE, True, True, "rm")]

def render_act3(img, texts, t, lt):
    draw_header_bar(img, texts, 3, "OUTS, RULE OF 4 & 2, AND MONTE CARLO", lt / 45.0)
    draw_glass_panel(img, 65, 130, 910, 795, r=28, border_color=(65, 105, 118), glow_color=C_CYAN, glow_strength=0.14)
    draw_glass_panel(img, 1005, 130, 850, 795, r=28, border_color=(70, 115, 85), glow_color=C_MINT, glow_strength=0.14)
    texts += [(105, 175, "52-CARD UNIVERSE: COUNTING YOUR OUTS", 27, C_WHITE, True, False, "lm"), (105, 215, "Hero: K♠ Q♠   •   Flop: J♠ 8♦ 3♠   (9 Flush Outs in 47 unseen cards)", 20, C_CYAN, False, False, "lm")]
    ranks_o = ['A','K','Q','J','T','9','8','7','6','5','4','3','2']; used = {'Ks','Qs','Js','8d','3s'}
    outs = [r+'s' for r in ranks_o if (r+'s') not in used]; active = set(outs[:int(clamp01((lt-12.5)/5.5)*len(outs))])
    sx0, sy0, cw, ch, gx, gy = 108, 268, 56, 76, 8, 12
    for ri, s in enumerate(['s','h','d','c']):
        for ci, r in enumerate(ranks_o):
            code = r+s; x, y = sx0+ci*(cw+gx), sy0+ri*(ch+gy); is_o, is_u = code in active, code in used
            bg, bcol, tcol = ((14,48,66),C_CYAN,C_CYAN) if is_o else (((26,28,34),(82,86,94),(96,100,108)) if is_u else ((18,22,30),(42,48,58),(118,128,140)))
            cv2.rectangle(img, (x, y), (x+cw, y+ch), bg, -1); cv2.rectangle(img, (x, y), (x+cw, y+ch), bcol, 2 if is_o else 1, cv2.LINE_AA)
            texts.append((x+cw//2, y+22, '10' if r=='T' else r, 19, tcol, True, False, "mm"))
            scol = C_CYAN if is_o else ((85,88,95) if is_u else ((220,50,70) if s in ('h','d') else (140,148,158)))
            paste_rgba(img, get_suit_rgba(24, s, scol), x+cw//2, y+50)
    if lt >= 20.5:
        draw_glass_panel(img, 108, 650, 400, 230, r=20, fill=(18, 32, 46), border_color=C_CYAN, glow_color=C_CYAN, glow_strength=0.18)
        texts += [(308,690,"FLOP (2 CARDS LEFT)",20,C_CYAN,True,True,"mm"),(308,750,"9 × 4 = 36%",44,C_WHITE,True,False,"mm"),(308,805,"Exact: 35.0%  (Only 1% off!)",20,C_MUTED,False,False,"mm"),(308,845,"Beats 50% Pot Bet (25% needed)",18,C_MINT,True,False,"mm")]
    if lt >= 27.5:
        draw_glass_panel(img, 535, 650, 400, 230, r=20, fill=(18, 38, 30), border_color=C_MINT, glow_color=C_MINT, glow_strength=0.18)
        texts += [(735,690,"TURN (1 CARD LEFT)",20,C_MINT,True,True,"mm"),(735,750,"9 × 2 = 18%",44,C_WHITE,True,False,"mm"),(735,805,"Exact: 19.6%  (9 / 46 cards)",20,C_MUTED,False,False,"mm"),(735,845,"18% < 25% -> Fold or Bluff!",18,C_CORAL,True,False,"mm")]
    texts += [(1045, 175, "MONTE CARLO LIVE CONVERGENCE", 27, C_WHITE, True, False, "lm"), (1045, 215, "Simulating 2,000 random Turn + River runouts in real time", 20, C_MUTED, False, False, "lm")]
    gx0, gy0, gw, gh = 1075, 280, 735, 390; cv2.rectangle(img, (gx0, gy0), (gx0+gw, gy0+gh), (14, 18, 26), -1)
    for p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        yy = int(gy0+gh-(p/0.70)*gh); cv2.line(img, (gx0, yy), (gx0+gw, yy), (32, 40, 52), 1); texts.append((gx0-12, yy, f"{int(p*100)}%", 16, C_MUTED, False, True, "rm"))
    for ix, lx in enumerate(["0", "500", "1,000", "1,500", "2,000"]): texts.append((int(gx0+(ix/4.0)*gw), gy0+gh+22, lx, 16, C_MUTED, False, True, "mm"))
    ye = int(gy0+gh-(0.35/0.70)*gh)
    for xd in range(gx0, gx0+gw, 18): cv2.line(img, (xd, ye), (min(gx0+gw, xd+10), ye), C_GOLD, 2)
    texts.append((gx0+gw-10, ye-18, "35.0% EXACT MATH", 16, C_GOLD, True, True, "rm"))
    mp = clamp01((lt-33.5)/9.0); n_pts = max(2, int(mp*len(MC_CUM)))
    if mp > 0.01:
        pts = [(int(gx0+(i/(len(MC_CUM)-1))*gw), int(gy0+gh-np.clip(MC_CUM[i]/0.70,0,1)*gh)) for i in range(n_pts)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, C_CYAN, 3, cv2.LINE_AA); cv2.circle(img, pts[-1], 8, C_MINT, -1, cv2.LINE_AA)
        tv, ev = int(mp*2000), MC_CUM[n_pts-1]*100.0
    else: tv, ev = 0, 0.0
    draw_glass_panel(img, 1050, 735, 760, 145, r=20, fill=(18, 24, 34), border_color=C_GOLD)
    texts += [(1100, 780, f"SIMULATED TRIALS:  {tv:,}", 23, C_WHITE, True, True, "lm"), (1100, 828, f"CONVERGED EQUITY:  {ev:.1f}%", 28, C_MINT, True, True, "lm"), (1760, 806, "LAW OF LARGE\nNUMBERS", 20, C_GOLD, True, True, "rm")]

def render_act4(img, texts, t, lt):
    draw_header_bar(img, texts, 4, "EXPECTED VALUE (+EV): THINKING IN 10,000 HANDS", lt / 50.0)
    draw_glass_panel(img, 65, 130, 845, 795, r=28, border_color=(95, 75, 115), glow_color=C_VIOLET, glow_strength=0.14)
    draw_glass_panel(img, 940, 130, 915, 795, r=28, border_color=(65, 115, 90), glow_color=C_MINT, glow_strength=0.14)
    is_plus = lt >= 21.5
    if not is_plus:
        title, sub, rt, rs, wp, lp_s = "THE -EV TRAP (9 OUTS ON TURN)", "Calling $100 into $200 with 19.6% Equity (Needs 25%)", "CALL $100", "Pot: $300", "19.6%", "80.4%"
        wl, we, wr, ll, le, lr = "WIN +$300", "0.196 × (+$300)", "= +$58.80", "LOSE -$100", "0.804 × (-$100)", "= -$80.40"
        net_s, net_c, net_f = "NET EV  =  +$58.80 - $80.40  =  -$21.60 / HAND", C_CORAL, (42, 18, 28)
    else:
        title, sub, rt, rs, wp, lp_s = "THE +EV MONSTER (15 OUTS ON FLOP)", "Calling $200 to win $400 with 54.1% Equity (Needs 33.3%)", "CALL $200", "Pot: $400", "54.1%", "45.9%"
        wl, we, wr, ll, le, lr = "WIN +$400", "0.541 × (+$400)", "= +$216.40", "LOSE -$200", "0.459 × (-$200)", "= -$91.80"
        net_s, net_c, net_f = "NET EV  =  +$216.40 - $91.80  =  +$124.60 / HAND", C_MINT, (16, 42, 32)
    texts += [(110, 175, title, 26, C_WHITE, True, False, "lm"), (110, 215, sub, 20, C_MUTED, False, False, "lm")]
    bp = ease_out_cubic(lt / 1.5)
    draw_bezier_curve(img, (330, 495), (400, 495), (400, 355), (470, 355), C_MINT, 4, bp, orb_phase=lt*0.8)
    draw_bezier_curve(img, (330, 540), (400, 540), (400, 680), (470, 680), C_CORAL, 4, bp, orb_phase=lt*0.8+0.4)
    draw_glass_panel(img, 110, 445, 220, 145, r=20, fill=(24,30,42), border_color=C_GOLD, glow_color=C_GOLD, glow_strength=0.20)
    draw_glass_panel(img, 470, 275, 390, 165, r=20, fill=(16,42,32), border_color=C_MINT, glow_color=C_MINT, glow_strength=0.22)
    draw_glass_panel(img, 470, 600, 390, 165, r=20, fill=(42,18,28), border_color=C_CORAL, glow_color=C_CORAL, glow_strength=0.22)
    draw_glass_panel(img, 110, 795, 750, 95, r=20, fill=net_f, border_color=net_c, glow_color=net_c, glow_strength=0.25)
    texts += [(220,492,rt,24,C_GOLD,True,True,"mm"),(220,535,rs,20,C_WHITE,False,False,"mm"),
              (372,362,wp,22,C_MINT,True,True,"mm"),(665,322,wl,28,C_MINT,True,False,"mm"),(665,368,we,21,C_WHITE,False,True,"mm"),(665,405,wr,25,C_MINT,True,True,"mm"),
              (372,676,lp_s,22,C_CORAL,True,True,"mm"),(665,647,ll,28,C_CORAL,True,False,"mm"),(665,693,le,21,C_WHITE,False,True,"mm"),(665,730,lr,25,C_CORAL,True,True,"mm"),
              (485,842,net_s,24,net_c,True,True,"mm")]
    texts += [(985, 175, "WHY RESULTS LIE — OVER 1,000 IDENTICAL SPOTS", 26, C_WHITE, True, False, "lm"), (985, 215, "Variance creates fake winners short-term. Math wins long-term.", 20, C_MUTED, False, False, "lm")]
    cx0, cy0, cw, ch = 1020, 280, 785, 460; cv2.rectangle(img, (cx0, cy0), (cx0+cw, cy0+ch), (14, 18, 26), -1)
    y_zero = int(cy0 + ch*0.58)
    for vv, lbl in [(100000,"+$100k"),(50000,"+$50k"),(0,"$0"),(-50000,"-$50k")]:
        yy = int(y_zero - (vv/135000)*(ch*0.54))
        if cy0 <= yy <= cy0+ch:
            cv2.line(img, (cx0, yy), (cx0+cw, yy), (62,70,82) if vv==0 else (28,34,44), 2 if vv==0 else 1)
            texts.append((cx0-10, yy, lbl, 16, C_WHITE if vv==0 else C_MUTED, False, True, "rm"))
    for ix, lx in enumerate(["0", "250", "500", "750", "1,000 Hands"]): texts.append((int(cx0+(ix/4.0)*cw), cy0+ch+22, lx, 15, C_MUTED, False, True, "mm"))
    rp = clamp01((lt-29.0)/18.0)
    if rp > 0.01:
        ne = max(2, int(rp*BR_N))
        cv2.line(img, (cx0, y_zero), (int(cx0+rp*cw), int(y_zero-(124600*rp/135000)*(ch*0.54))), C_GOLD, 2, cv2.LINE_AA)
        pts_p = [(int(cx0+(i/(BR_N-1))*cw), int(np.clip(y_zero-(BANK_PLUS[i]/135000)*(ch*0.54), cy0+6, cy0+ch-6))) for i in range(ne)]
        pts_m = [(int(cx0+(i/(BR_N-1))*cw), int(np.clip(y_zero-(BANK_MINUS[i]/135000)*(ch*0.54), cy0+6, cy0+ch-6))) for i in range(ne)]
        cv2.polylines(img, [np.array(pts_m, np.int32)], False, C_CORAL, 3, cv2.LINE_AA)
        cv2.polylines(img, [np.array(pts_p, np.int32)], False, C_MINT, 4, cv2.LINE_AA)
        cv2.circle(img, pts_p[-1], 8, C_MINT, -1, cv2.LINE_AA); cv2.circle(img, pts_m[-1], 8, C_CORAL, -1, cv2.LINE_AA)
        vp_, vm_ = BANK_PLUS[ne-1], BANK_MINUS[ne-1]
        texts.append((min(cx0+cw-10, pts_p[-1][0]+12), max(cy0+20, pts_p[-1][1]-18), f"{'+' if vp_>=0 else '-'}${abs(vp_):,.0f}", 18, C_MINT, True, True, "lm"))
        texts.append((min(cx0+cw-10, pts_m[-1][0]+12), min(cy0+ch-20, pts_m[-1][1]+18), f"{'+' if vm_>=0 else '-'}${abs(vm_):,.0f}", 18, C_CORAL, True, True, "lm"))
    draw_glass_panel(img, 1015, 795, 380, 96, r=18, fill=(16,42,32), border_color=C_MINT)
    draw_glass_panel(img, 1425, 795, 380, 96, r=18, fill=(42,18,28), border_color=C_CORAL)
    texts += [(1205,825,"+EV SHARK (+$124.60/hand)",19,C_MINT,True,True,"mm"),(1205,860,"Ignores variance -> +$100k+",18,C_WHITE,False,False,"mm"),
              (1615,825,"-EV GAMBLER (-$45/hand)",19,C_CORAL,True,True,"mm"),(1615,860,"Lucky heater -> crashes red",18,C_WHITE,False,False,"mm")]

def render_act5(img, texts, t, lt):
    draw_header_bar(img, texts, 5, "POSITION & THE 13×13 RANGE MATRIX", lt / 45.0)
    draw_glass_panel(img, 65, 130, 825, 795, r=28, border_color=(75, 86, 98), glow_color=C_GOLD, glow_strength=0.14)
    draw_glass_panel(img, 920, 130, 935, 795, r=28, border_color=(65, 105, 125), glow_color=C_CYAN, glow_strength=0.14)
    stage = 0 if lt < 14.0 else (1 if lt < 22.0 else 2)
    active_seat, active_pct = ["UTG","CO","BTN"][stage], ["14%","28%","48%"][stage]
    tcx, tcy = 477, 455
    cv2.ellipse(img, (tcx, tcy), (275, 155), 0, 0, 360, (22, 34, 46), -1, cv2.LINE_AA)
    cv2.ellipse(img, (tcx, tcy), (275, 155), 0, 0, 360, C_GOLD, 3, cv2.LINE_AA)
    texts += [(105,175,"6-MAX POSITION RADAR: ACTING LAST = POWER",26,C_WHITE,True,False,"lm"),
              (105,215,"You see every opponent's move BEFORE deciding your own",20,C_MUTED,False,False,"lm"),
              (tcx,tcy-14,f"{active_seat} ({active_pct})",28,C_MINT if stage==2 else C_GOLD,True,True,"mm"),
              (tcx,tcy+24,"Acts FIRST -> Tight!" if stage==0 else ("Acts LAST -> Huge Edge!"),19,C_WHITE,False,False,"mm")]
    for name, pct, dx, dy in [("UTG","14%",-220,-140),("HJ","19%",0,-185),("CO","28%",220,-140),("BTN","48%",220,145),("SB","42%",0,188),("BB","DEF",-220,145)]:
        act = (name == active_seat); scol = (C_MINT if stage==2 else C_GOLD) if act else (75,85,98)
        draw_glass_panel(img, tcx+dx-68, tcy+dy-38, 136, 76, r=16, fill=(18,46,34) if act else (24,30,42), border_color=scol, glow_color=scol if act else None, glow_strength=0.35)
        texts += [(tcx+dx,tcy+dy-11,name,21,C_WHITE if act else C_MUTED,True,True,"mm"),(tcx+dx,tcy+dy+17,pct,18,scol if act else C_GOLD,True,True,"mm")]
    eq_p = ease_out_cubic((lt-36.0)/3.0) if lt>=36.0 else 0.35
    draw_glass_panel(img, 110, 710, 735, 170, r=20, fill=(18,24,34), border_color=(65,76,88))
    texts += [(140,745,"EQUITY REALIZATION BY POSITION",20,C_GOLD,True,True,"lm"),(140,795,"UTG (Out of Position)",20,C_CORAL,True,False,"lm"),(140,840,"BTN (In Position)",20,C_MINT,True,False,"lm"),(815,795,f"{int(75*eq_p)}%",24,C_CORAL,True,True,"rm"),(815,840,f"{int(115*eq_p)}%",24,C_MINT,True,True,"rm")]
    cv2.rectangle(img, (395,785), (740,804), (34,40,50), -1); cv2.rectangle(img, (395,785), (395+int(345*(0.75/1.25)*eq_p),804), C_CORAL, -1)
    cv2.rectangle(img, (395,830), (740,849), (34,40,50), -1); cv2.rectangle(img, (395,830), (395+int(345*(1.15/1.25)*eq_p),849), C_MINT, -1)
    ranks13 = ['A','K','Q','J','T','9','8','7','6','5','4','3','2']
    texts += [(960,175,f"13×13 GTO OPENING RANGE: {active_seat} ({active_pct})",26,C_WHITE,True,False,"lm"), (960,215,"Diagonal = Pairs  •  Top-Right = Suited  •  Bottom-Left = Offsuit",20,C_MUTED,False,False,"lm")]
    mx0, my0, cell, gap, kjo_hl = 1090, 245, 42, 4, (lt>=30.0)
    for ri, r1 in enumerate(ranks13):
        for ci, r2 in enumerate(ranks13):
            x, y = mx0+ci*(cell+gap), my0+ri*(cell+gap)
            if ri==ci: lbl, in_u, in_c, in_b = r1+r2, ri<=6, ri<=9, True
            elif ri<ci:
                lbl = r1+r2+'s'
                in_u = (ri==0 and ci<=4) or (ri==1 and ci<=3) or (ri==2 and ci==3)
                in_c = (ri<=3 and ci<=7) or (ri==0) or (ri==4 and ci<=6)
                in_b = (ri<=4) or (ri==5 and ci<=8) or (ri<=8 and ci<=ri+3) or (ri==0)
            else:
                lbl = r2+r1+'o'
                in_u = (ci==0 and ri<=2) or (ci==1 and ri==2)
                in_c = (ci==0 and ri<=5) or (ci==1 and ri<=3)
                in_b = (ci==0 and ri<=8) or (ci==1 and ri<=5) or (ci==2 and ri<=5) or (ci==3 and ri<=4)
            if lbl=='KJo' and kjo_hl: bg, bcol, tcol = (20,75,155), C_CYAN, C_WHITE
            elif in_u: bg, bcol, tcol = (140,100,18), C_GOLD, C_WHITE
            elif stage>=1 and in_c: bg, bcol, tcol = (20,95,110), C_CYAN, C_WHITE
            elif stage>=2 and in_b: bg, bcol, tcol = (24,98,65), C_MINT, C_WHITE
            else: bg, bcol, tcol = (20,24,34), (44,52,62), (90,98,108)
            cv2.rectangle(img, (x,y), (x+cell,y+cell), bg, -1); cv2.rectangle(img, (x,y), (x+cell,y+cell), bcol, 2 if (lbl=='KJo' and kjo_hl) else 1)
            texts.append((x+cell//2, y+cell//2, lbl, 13, tcol, True, False, "mm"))
    for sx, scol, label in [(970,C_GOLD,"UTG Core (14%)"),(1235,C_MINT,"BTN Expansion (48%)"),(1545,C_CYAN,"KJo: Fold UTG / Raise BTN")]:
        cv2.rectangle(img, (sx,869), (sx+18,887), scol, -1); texts.append((sx+28, 878, label, 18, C_WHITE, True, False, "lm"))

def render_act6(img, texts, t, lt):
    draw_header_bar(img, texts, 6, "POLARIZED BLUFFING & MINIMUM DEFENSE (MDF)", lt / 35.0)
    draw_glass_panel(img, 65, 130, 910, 795, r=28, border_color=(125, 75, 145), glow_color=C_VIOLET, glow_strength=0.16)
    draw_glass_panel(img, 1005, 130, 850, 795, r=28, border_color=(115, 95, 65), glow_color=C_GOLD, glow_strength=0.15)
    texts += [(105,175,"THE POLARIZED RANGE SPECTRUM",27,C_WHITE,True,False,"lm"),(105,215,"Bet ONLY your Monsters and your Bluffs — check medium hands",20,C_MUTED,False,False,"lm")]
    gx0, gy0, gw, gh = 115, 275, 810, 320; cv2.rectangle(img, (gx0, gy0), (gx0+gw, gy0+gh), (14, 18, 26), -1)
    xs = np.linspace(0, 1, 240); rise = ease_out_cubic((lt-3.0)/2.0)
    bc, vc, mc = 0.65*rise*np.exp(-((xs-0.14)/0.075)**2), 0.74*rise*np.exp(-((xs-0.86)/0.085)**2), 0.11*rise*np.exp(-((xs-0.50)/0.18)**2)
    yb = gy0 + gh - 20
    for i in range(len(xs)-1):
        x1 = int(gx0 + xs[i]*gw)
        hv, fc = (bc[i], (75,42,108)) if xs[i]<0.28 else ((vc[i], (108,80,14)) if xs[i]>0.70 else (mc[i], (30,36,46)))
        cv2.line(img, (x1, yb), (x1, int(yb - hv*(gh-70))), fc, 4)
    cv2.polylines(img, [np.array([(int(gx0+x*gw), int(yb-y*(gh-70))) for x,y in zip(xs[:76], bc[:76])], np.int32)], False, C_VIOLET, 4, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(int(gx0+x*gw), int(yb-y*(gh-70))) for x,y in zip(xs[68:172], mc[68:172])], np.int32)], False, (108,118,130), 3, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(int(gx0+x*gw), int(yb-y*(gh-70))) for x,y in zip(xs[164:], vc[164:])], np.int32)], False, C_GOLD, 4, cv2.LINE_AA)
    texts += [(228,308,"BLUFFS",23,C_VIOLET,True,True,"mm"),(228,338,"(Missed Draws)",17,C_WHITE,False,False,"mm"),
              (520,470,"CHECK ZONE",21,C_MUTED,True,True,"mm"),(520,500,"Bluff-Catchers / Medium Pairs",17,C_MUTED,False,False,"mm"),
              (810,302,"VALUE NUTS",23,C_GOLD,True,True,"mm"),(810,332,"(Sets, Flushes)",17,C_WHITE,False,False,"mm")]
    br = 0.25 + 0.083*ease_in_out((lt-15.0)/3.0)
    draw_glass_panel(img, 115, 635, 810, 245, r=22, fill=(24,20,32), border_color=C_VIOLET)
    bx, by, bw, bh = 155, 735, 730, 54; sx = int(bw*br)
    cv2.rectangle(img, (bx,by), (bx+sx,by+bh), C_VIOLET, -1); cv2.rectangle(img, (bx+sx+4,by), (bx+bw,by+bh), C_GOLD, -1)
    texts += [(155,682,f"OPTIMAL BLUFF-TO-VALUE RATIO  ({'100%' if br>0.30 else '50%'} POT BET)",23,C_WHITE,True,True,"lm"),
              (bx+sx//2,by+27,f"{br*100:.1f}% BLUFF",20,C_WHITE,True,True,"mm"),
              (bx+sx+(bw-sx)//2,by+27,f"{(1-br)*100:.1f}% VALUE",21,(16,20,28),True,True,"mm"),
              (520,832,"1 Bluff for every 2 Value Hands  ->  Opponent's bluff-catchers earn ZERO EV!",19,C_CYAN,True,False,"mm")]
    mdf = 0.67 - 0.17*ease_in_out((lt-24.0)/3.0); gcx, gcy, gr = 1430, 445, 145; ad = int(360*mdf)
    cv2.circle(img, (gcx, gcy), gr, (32, 38, 48), 26, cv2.LINE_AA)
    cv2.ellipse(img, (gcx, gcy), (gr, gr), -90, 0, ad, C_MINT, 26, cv2.LINE_AA)
    cv2.ellipse(img, (gcx, gcy), (gr, gr), -90, ad, 360, C_CORAL, 26, cv2.LINE_AA)
    texts += [(1045,175,"MINIMUM DEFENSE FREQUENCY (MDF)",27,C_WHITE,True,False,"lm"),(1045,215,"How often you MUST call/raise so Villain cannot auto-profit",20,C_MUTED,False,False,"lm"),
              (gcx,gcy-20,f"MDF = {int(round(mdf*100))}%",42,C_MINT,True,True,"mm"),(gcx,gcy+26,"on 100% Pot Bet" if mdf<0.55 else "on 50% Pot Bet",19,C_WHITE,False,False,"mm"),
              (1200,445,f"FOLD\n≤ {int(round((1-mdf)*100))}%",21,C_CORAL,True,True,"mm"),(1660,445,f"DEFEND\n≥ {int(round(mdf*100))}%",21,C_MINT,True,True,"mm")]
    draw_glass_panel(img, 1045, 635, 770, 245, r=22, fill=(18, 28, 38), border_color=C_CYAN)
    texts.append((1430, 675, "MDF  =  POT  /  (POT + BET)", 26, C_GOLD, True, True, "mm"))
    for bx_m, by_m, lbl, val, col in [(1070,718,"33% POT BET","Defend 75%",C_MINT),(1445,718,"50% POT BET","Defend 67%",C_CYAN),(1070,795,"100% POT BET","Defend 50%",C_GOLD),(1445,795,"200% OVERBET","Defend 33%",C_VIOLET)]:
        draw_glass_panel(img, bx_m, by_m, 345, 62, r=14, fill=(22, 26, 36), border_color=col)
        texts += [(bx_m+20, by_m+31, lbl, 18, col, True, True, "lm"), (bx_m+325, by_m+31, val, 19, C_WHITE, True, True, "rm")]

def render_act7(img, texts, t, lt):
    draw_header_bar(img, texts, 7, "GRAND FINALE: SOLVING THE OPENING HAND", lt / 29.0)
    rh = lt >= 22.0
    cv2.ellipse(img, (960, 488), (500, 212), 0, 0, 360, (20, 36, 40), -1, cv2.LINE_AA)
    cv2.ellipse(img, (960, 488), (500, 212), 0, 0, 360, C_MINT if rh else C_CYAN, 3, cv2.LINE_AA)
    for idx, c in enumerate(['9s', '7d', '2s']):
        draw_playing_card(img, 680+idx*140, 470, 118, 166, c, glow_color=C_MINT if (rh and c.endswith('s')) else (C_GOLD if c.endswith('s') else None))
    tf = -1.0 if lt < 19.0 else -math.cos(math.pi * ease_out_cubic((lt-19.0)/0.6))
    rf = -1.0 if lt < 22.0 else -math.cos(math.pi * ease_out_cubic((lt-22.0)/0.6))
    draw_playing_card(img, 680+3*140, 470, 118, 166, '4c', flip_scale=tf)
    draw_playing_card(img, 680+4*140, 470, 118, 166, 'Js', glow_color=C_MINT if (rh and rf>0.3) else None, flip_scale=rf)
    draw_playing_card(img, 892, 768, 126, 178, 'As', glow_color=C_MINT if rh else C_CYAN)
    draw_playing_card(img, 1028, 768, 126, 178, 'Ks', glow_color=C_MINT if rh else C_CYAN)
    draw_playing_card(img, 902, 215, 104, 146, 'Qh', glow_color=C_CORAL, dimmed=rh)
    draw_playing_card(img, 1018, 215, 104, 146, 'Qc', glow_color=C_CORAL, dimmed=rh)
    if rh:
        texts.append((960, 595, "RIVER JACK OF SPADES  •  ACE-HIGH NUT FLUSH!", 23, C_MINT, True, True, "mm"))
        rp = clamp01((lt - 22.2) / 1.5)
        if rp < 0.99: cv2.circle(img, (960, 488), int(120 + rp*540), C_MINT, max(1, int(6*(1-rp))), cv2.LINE_AA)
    else:
        texts.append((960, 595, "FLOP  $200 POT  •  VILLAIN SHOVES $200 ALL-IN", 22, C_GOLD, True, True, "mm"))
    if lt >= 5.5:
        draw_glass_panel(img, 55, 130, 390, 210, r=22, border_color=C_GOLD, glow_color=C_GOLD, glow_strength=0.20)
        texts += [(250,168,"01 • POT ODDS PRICE",19,C_GOLD,True,True,"mm"),(250,232,"33.3%",56,C_WHITE,True,False,"mm"),(250,295,"$200 / $600 Final Pot",20,C_MUTED,False,False,"mm")]
    if lt >= 11.5:
        draw_glass_panel(img, 55, 580, 390, 230, r=22, border_color=C_CYAN, glow_color=C_CYAN, glow_strength=0.20)
        texts += [(250,618,"02 • HERO EQUITY (FLOP)",19,C_CYAN,True,True,"mm"),(250,682,"54.1%",56,C_CYAN,True,False,"mm"),(250,742,"15 Outs: 9 Spades + 3A + 3K",20,C_WHITE,False,False,"mm"),(250,778,"54.1%  >  33.3% Required!",20,C_MINT,True,True,"mm")]
    if lt >= 17.0:
        draw_glass_panel(img, 1475, 130, 390, 210, r=22, border_color=C_MINT, glow_color=C_MINT, glow_strength=0.22)
        texts += [(1670,168,"03 • EXPECTED VALUE",19,C_MINT,True,True,"mm"),(1670,232,"+$124.60",52,C_MINT,True,False,"mm"),(1670,295,"Printed per hand on average",20,C_MUTED,False,False,"mm")]
    if lt >= 18.2:
        draw_glass_panel(img, 1475, 580, 390, 230, r=22, fill=(16,48,32), border_color=C_MINT, glow_color=C_MINT, glow_strength=0.35)
        texts += [(1670,622,"04 • GTO VERDICT",19,C_MINT,True,True,"mm"),(1670,690,"SNAP CALL",48,C_WHITE,True,False,"mm"),(1670,755,"HERO WINS $600 POT" if rh else "PROFITABLE EVERY TIME",21,C_GOLD,True,True,"mm")]

ACTS = [
    (0.0,   30.0,  render_act1),
    (30.0,  70.0,  render_act2),
    (70.0,  115.0, render_act3),
    (115.0, 165.0, render_act4),
    (165.0, 210.0, render_act5),
    (210.0, 245.0, render_act6),
    (245.0, 274.0, render_act7),
]

def get_active_caption(t):
    for st, en, txt, kw in NARRATION_CUES:
        if st <= t <= en: return txt, kw
    return None, None

def render_frame_at_time(t, burned_captions=True):
    img = make_animated_bg(t)
    texts = []
    fade = 1.0
    for st, en, fn in ACTS:
        if st <= t < en or (en == TOTAL_DURATION and t >= st):
            lt = t - st
            fn(img, texts, t, lt)
            if lt < 0.30 and st > 0.0: fade = lt / 0.30
            elif (en - t) < 0.25 and en < TOTAL_DURATION: fade = max(0.0, (en - t) / 0.25)
            break
    cap_draws = []
    if burned_captions:
        txt, kw = get_active_caption(t)
        if txt: cap_draws = prepare_caption(img, txt, kw)
    img = render_all_text_once(img, texts, cap_draws)
    if fade < 0.999:
        img = (img.astype(np.float32) * fade).astype(np.uint8)
    return img

def main():
    parser = argparse.ArgumentParser(description="Render Poker Math Pro YouTube Video")
    parser.add_argument("--out", default="poker_video_out", help="Output folder")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (30 or 60)")
    parser.add_argument("--preview", action="store_true", help="Fast 720p 15fps preview")
    parser.add_argument("--no-tts", action="store_true", help="Disable macOS `say` TTS (export SFX only)")
    parser.add_argument("--no-captions", action="store_true", help="Disable burned-in captions (keep SRT)")
    parser.add_argument("--voice", default=None, help="Optional macOS `say` voice (e.g. Daniel, Samantha)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    fps = 15 if args.preview else args.fps
    out_w, out_h = (1280, 720) if args.preview else (W, H)
    use_tts = (not args.no_tts) and (platform.system() == "Darwin") and (shutil.which("say") is not None)
    if (not args.no_tts) and not use_tts:
        print("macOS `say` not detected — generating SFX-only stem + SRT captions.")

    srt_path, txt_path = export_srt_and_script(args.out)
    sfx_wav, master_wav = synthesize_audio_tracks(args.out, use_mac_tts=use_tts, voice_name=args.voice)
    audio_to_mux = master_wav if master_wav else sfx_wav

    raw_video = os.path.join(args.out, "poker_video_silent.mp4")
    final_video = os.path.join(args.out, "poker_math_final.mp4")
    writer = cv2.VideoWriter(raw_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    total_frames = int(TOTAL_DURATION * fps)

    print(f"Rendering {total_frames} frames ({out_w}x{out_h} @ {fps}fps)...")
    t0 = time.time()
    for fi in range(total_frames):
        fr = render_frame_at_time(fi / fps, burned_captions=(not args.no_captions))
        if (out_w, out_h) != (W, H):
            fr = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(fr[:, :, ::-1])  # RGB -> BGR
        if fi % (fps * 5) == 0 and fi > 0:
            pct = (fi / total_frames) * 100.0
            eta = ((time.time() - t0) / fi) * (total_frames - fi)
            print(f"  {pct:5.1f}%  ({fi}/{total_frames})  ETA: {eta/60:.1f} min")
    writer.release()

    if shutil.which("ffmpeg"):
        print("Muxing H.264 video + stereo audio with ffmpeg...")
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", raw_video, "-i", audio_to_mux,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-shortest", final_video
        ], check=True)
        print(f"\nDONE! Final YouTube MP4: {final_video}")
    else:
        print(f"\nffmpeg not found. Silent MP4 saved at: {raw_video}")
        print(f"Install ffmpeg (`brew install ffmpeg`) and mux:\n"
              f"  ffmpeg -i {raw_video} -i {audio_to_mux} -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest {final_video}")
    print(f"Stems saved:\n  SFX Only : {sfx_wav}\n  SRT Subs : {srt_path}\n  Script   : {txt_path}")

if __name__ == "__main__":
    main()
