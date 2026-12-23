#!/usr/bin/env python3
"""
music_txt_encoder.py
High-speed lossless encoder/decoder to convert MP3 audio files into .txt and back.
"""

import os
import sys
import time
import zlib
import base64
import argparse

HEADER_MAGIC = b"MTX1"  # File identifier tag

# Human-readable warning banner placed at the top of generated .txt files
TXT_BANNER = (
    "================================================================================\n"
    "MESSAGE: THIS IS AN ENCODED MP3 FILE.\n"
    "PLEASE USE music_txt_encoder.py TO DECODE AND USE IT. READ NO FURTHER!\n"
    "================================================================================\n"
    "--- PAYLOAD START ---\n"
)
PAYLOAD_DELIMITER = b"--- PAYLOAD START ---"


def format_size(num_bytes: int) -> str:
    """Format bytes into human-readable units."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def encode_mp3_to_txt(input_path: str, output_path: str = None) -> str:
    """Compress and encode an MP3 file into a .txt file with header warning."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = f"{base}.txt"

    print(f"[*] Encoding '{input_path}'...")
    start_time = time.perf_counter()

    with open(input_path, "rb") as f:
        raw_data = f.read()

    orig_size = len(raw_data)

    # Attempt fast zlib compression
    compressed = zlib.compress(raw_data, level=6)

    # Use compressed data only if it saves space
    if len(compressed) < orig_size:
        payload = HEADER_MAGIC + b"Z" + compressed
    else:
        payload = HEADER_MAGIC + b"R" + raw_data

    # Convert binary to fast ASCII Base64
    encoded_bytes = base64.b64encode(payload)

    # Write warning message header followed by payload
    with open(output_path, "wb") as f:
        f.write(TXT_BANNER.encode("utf-8") + encoded_bytes)

    elapsed = time.perf_counter() - start_time
    txt_size = os.path.getsize(output_path)
    speed_mbs = (orig_size / (1024 * 1024)) / max(elapsed, 0.0001)

    print(f"[+] Done! Saved to: {output_path}")
    print(f"    Original Size : {format_size(orig_size)} ({orig_size:,} bytes)")
    print(f"    Text File Size: {format_size(txt_size)} ({txt_size:,} bytes)")
    print(f"    Time Elapsed  : {elapsed:.3f}s ({speed_mbs:.1f} MB/s)\n")
    return output_path


def decode_txt_to_mp3(input_path: str, output_path: str = None) -> str:
    """Decode and decompress a .txt file back into an MP3 file."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = f"{base}_restored.mp3"

    print(f"[*] Decoding '{input_path}'...")
    start_time = time.perf_counter()

    with open(input_path, "rb") as f:
        raw_content = f.read()

    # Separate header warning message if present
    if PAYLOAD_DELIMITER in raw_content:
        encoded_data = raw_content.split(PAYLOAD_DELIMITER, 1)[1].strip()
    else:
        encoded_data = raw_content.strip()

    # Decode base64 bytes
    payload = base64.b64decode(encoded_data)

    if payload.startswith(HEADER_MAGIC):
        flag = payload[4:5]
        content = payload[5:]
        if flag == b"Z":
            mp3_data = zlib.decompress(content)
        elif flag == b"R":
            mp3_data = content
        else:
            raise ValueError("Corrupted file: invalid compression flag.")
    else:
        # Fallback for plain Base64 files
        try:
            mp3_data = zlib.decompress(payload)
        except Exception:
            mp3_data = payload

    with open(output_path, "wb") as f:
        f.write(mp3_data)

    elapsed = time.perf_counter() - start_time
    mp3_size = os.path.getsize(output_path)
    txt_size = len(raw_content)
    speed_mbs = (mp3_size / (1024 * 1024)) / max(elapsed, 0.0001)

    print(f"[+] Done! Saved to: {output_path}")
    print(f"    Text File Size: {format_size(txt_size)} ({txt_size:,} bytes)")
    print(f"    Restored MP3  : {format_size(mp3_size)} ({mp3_size:,} bytes)")
    print(f"    Time Elapsed  : {elapsed:.3f}s ({speed_mbs:.1f} MB/s)\n")
    return output_path


def interactive_menu():
    """Simple menu when run with no arguments."""
    print("=" * 45)
    print("       MUSIC <-> TXT ENCODER & DECODER       ")
    print("=" * 45)
    print("1) Encode MP3 -> TXT")
    print("2) Decode TXT -> MP3")
    print("3) Exit")

    choice = input("Select an option (1-3): ").strip()
    if choice == "1":
        path = input("Enter path to MP3 file: ").strip().strip('"')
        if path:
            encode_mp3_to_txt(path)
    elif choice == "2":
        path = input("Enter path to TXT file: ").strip().strip('"')
        if path:
            decode_txt_to_mp3(path)
    elif choice == "3":
        print("Goodbye!")
        sys.exit(0)
    else:
        print("[!] Invalid option.")


def main():
    if len(sys.argv) == 1:
        interactive_menu()
        return

    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        file_arg = sys.argv[1]
        ext = os.path.splitext(file_arg)[1].lower()
        if ext in [".mp3", ".wav", ".ogg", ".flac", ".m4a"]:
            encode_mp3_to_txt(file_arg)
            return
        elif ext in [".txt", ".b64"]:
            decode_txt_to_mp3(file_arg)
            return

    parser = argparse.ArgumentParser(
        description="Fast MP3 to TXT lossless encoder & decoder."
    )
    subparsers = parser.add_subparsers(dest="command", help="Mode: encode or decode")

    enc_parser = subparsers.add_parser("encode", help="Encode an MP3 into a TXT file")
    enc_parser.add_argument("input", help="Path to input .mp3 file")
    enc_parser.add_argument("-o", "--output", help="Optional output .txt path", default=None)

    dec_parser = subparsers.add_parser("decode", help="Decode a TXT back into an MP3 file")
    dec_parser.add_argument("input", help="Path to input .txt file")
    dec_parser.add_argument("-o", "--output", help="Optional output .mp3 path", default=None)

    args = parser.parse_args()

    try:
        if args.command == "encode":
            encode_mp3_to_txt(args.input, args.output)
        elif args.command == "decode":
            decode_txt_to_mp3(args.input, args.output)
        else:
            parser.print_help()
    except Exception as e:
        print(f"[!] Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()