import argparse
import os
import shutil
import subprocess
import sys


def compress_to_lowest_quality(input_path, output_path=None):
    # 1. Check if ffmpeg exists
    if not shutil.which("ffmpeg"):
        print("Error: 'ffmpeg' is not installed or not in your system PATH.")
        sys.exit(1)

    # 2. Check if input file exists
    if not os.path.isfile(input_path):
        print(f"Error: File '{input_path}' does not exist.")
        sys.exit(1)

    # 3. Default output name if none provided
    if not output_path:
        base, _ = os.path.splitext(input_path)
        output_path = f"{base}_lowest_quality.mp3"

    # FFmpeg command for absolute minimum standard MP3 quality:
    # -y        : Overwrite output file without asking
    # -ac 1     : Downmix to mono (cuts data rate in half)
    # -ar 8000  : 8000 Hz sample rate (lowest MPEG-2.5 Layer 3 rate)
    # -b:a 8k   : 8 kbps audio bitrate (lowest standard MP3 bitrate)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-codec:a",
        "libmp3lame",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-b:a",
        "8k",
        output_path,
    ]

    print(f"Crushing '{input_path}' to potato quality...")

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        print("FFmpeg failed with error:")
        print(e.stderr.decode(errors="replace"))
        sys.exit(1)

    # Print results
    original_size = os.path.getsize(input_path) / 1024
    compressed_size = os.path.getsize(output_path) / 1024

    print(f"\nDone! Saved to: {output_path}")
    print(f"Original size:   {original_size:.2f} KB")
    print(f"Compressed size: {compressed_size:.2f} KB")
    if original_size > 0:
        reduction = (1 - (compressed_size / original_size)) * 100
        print(f"Reduction:       {reduction:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compress an audio file to the lowest possible MP3 file size."
    )
    parser.add_argument("input_file", help="Path to the input audio/MP3 file")
    parser.add_argument(
        "-o",
        "--output",
        help="Optional: Path to output MP3 file",
        default=None,
    )

    args = parser.parse_args()
    compress_to_lowest_quality(args.input_file, args.output)
