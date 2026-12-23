#!/usr/bin/env python3
"""
generate_male_voices.py
Generates sample audio for ALL Kokoro male voices using kokoro-onnx.
"""

import os
import sys
import time
from pathlib import Path
import soundfile as sf
from kokoro_onnx import Kokoro

# --- CONFIGURATION ---
DEFAULT_PHRASE = (
    "In 1968, The Beatles were already a rockin' band. "
    "Paul, Ringo, John, and George were making rock and roll history."
)

# Output directory for the generated .wav files
OUTPUT_DIR = Path("output_male_voices")


def find_model_files():
    """Locate the model and voices bin files in kokoro_voice/ or current dir."""
    search_dirs = [
        Path("kokoro_voice"),
        Path("."),
        Path(__file__).resolve().parent / "kokoro_voice",
        Path(__file__).resolve().parent,
    ]
    for d in search_dirs:
        model = d / "kokoro-v1.0.onnx"
        voices = d / "voices-v1.0.bin"
        if model.is_file() and voices.is_file():
            return str(model), str(voices)

    raise FileNotFoundError(
        "Could not find 'kokoro-v1.0.onnx' and 'voices-v1.0.bin'.\n"
        "Make sure the 'kokoro_voice' folder is in your current working directory."
    )


def get_language_code(voice_name: str) -> str:
    """
    Select appropriate language code for phonemization.
    British voices sound best with 'en-gb'; all other voices use 'en-us'
    for an English prompt.
    """
    if voice_name.startswith("bm_"):
        return "en-gb"
    return "en-us"


def is_male_voice(voice_name: str) -> bool:
    """
    Kokoro naming convention:
      - 1st char: language (a=American, b=British, e=Spanish, etc.)
      - 2nd char: gender ('m' = male, 'f' = female)
      - 3rd char: '_'
    Examples: am_adam, am_michael, bm_george, em_alex, etc.
    """
    return len(voice_name) > 2 and voice_name[1] == "m" and voice_name[2] == "_"


def main():
    phrase = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PHRASE

    print("=" * 60)
    print(" Kokoro TTS: Male Voices Generator")
    print("=" * 60)
    print(f"Phrase: \"{phrase}\"\n")

    # 1. Locate and load model
    model_path, voices_path = find_model_files()
    print(f"Model file : {model_path}")
    print(f"Voices file: {voices_path}")
    print("Loading Kokoro engine into memory...")
    kokoro = Kokoro(model_path, voices_path)

    # 2. Extract and filter all male voices
    all_voices = kokoro.get_voices()
    male_voices = [v for v in all_voices if is_male_voice(v)]

    if not male_voices:
        print("[!] No male voices found in the voice database.")
        return

    # Categorize into English vs International
    english_males = [v for v in male_voices if v.startswith(("am_", "bm_"))]
    other_males = [v for v in male_voices if not v.startswith(("am_", "bm_"))]

    print(f"\nDiscovered {len(male_voices)} male voices total:")
    print(f"  • English ({len(english_males)}): {', '.join(english_males)}")
    if other_males:
        print(f"  • Other Accents ({len(other_males)}): {', '.join(other_males)}")

    # 3. Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving generated audio files to: ./{OUTPUT_DIR}/\n")

    # 4. Generate audio for each male voice
    success_count = 0
    total_start_time = time.time()

    for idx, voice in enumerate(male_voices, start=1):
        lang = get_language_code(voice)
        out_filename = OUTPUT_DIR / f"{voice}.wav"

        print(f"[{idx:2d}/{len(male_voices):2d}] Generating {voice:<14} (lang: {lang}) ... ", end="", flush=True)

        try:
            t0 = time.time()
            res = kokoro.create(
                text=phrase,
                voice=voice,
                speed=1.0,
                lang=lang,
            )
            # Handle kokoro-onnx return signature compatibility (2 or 3 items)
            samples, sample_rate = res[0], res[1]

            sf.write(str(out_filename), samples, sample_rate)
            duration = len(samples) / sample_rate
            gen_time = time.time() - t0
            print(f"OK ({gen_time:.2f}s | audio: {duration:.1f}s) -> {out_filename.name}")
            success_count += 1
        except Exception as e:
            print(f"FAILED ({e})")

    elapsed = time.time() - total_start_time
    print("\n" + "=" * 60)
    print(f"Done! Successfully generated {success_count}/{len(male_voices)} files in {elapsed:.2f}s.")
    print(f"Listen to them in: {OUTPUT_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()