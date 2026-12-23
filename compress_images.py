"""
compress_images.py
High-ratio downscaling compressor that packages images directly into a .zip.
"""

import os
import sys
import io
import argparse
import zipfile
from PIL import Image, ImageOps
from tqdm import tqdm
from colorama import init, Fore, Style

init(autoreset=True)

MAX_BOUNDING_BOX = (320, 320)
JPEG_QUALITY = 35

def format_bytes(byte_count: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB']:
        if byte_count < 1024.0:
            return f"{byte_count:.2f} {unit}"
        byte_count /= 1024.0
    return f"{byte_count:.2f} TB"

def process_image(file_path: str) -> bytes | None:
    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            
            # Remove Alpha channel / Palette for standard JPEG encoding
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Downsample preserving aspect ratio
            img.thumbnail(MAX_BOUNDING_BOX, Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            return buf.getvalue()
    except Exception:
        return None

def main():
    parser = argparse.ArgumentParser(description="Extreme image compression and packaging engine.")
    parser.add_argument("directory", help="Directory of source images")
    parser.add_argument("--out", default=None, help="Name of output zip file (optional)")
    args = parser.parse_args()

    source_dir = args.directory.rstrip("/\\")
    if not os.path.exists(source_dir):
        print(Fore.RED + f"[!] Source directory '{source_dir}' does not exist.")
        sys.exit(1)

    zip_filename = args.out or f"{source_dir}_compressed.zip"
    valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    entries = [f for f in os.listdir(source_dir) if f.lower().endswith(valid_exts)]

    if not entries:
        print(Fore.RED + f"[!] No valid images found in '{source_dir}'.")
        sys.exit(1)

    print(Fore.CYAN + Style.BRIGHT + "=" * 65)
    print(Fore.MAGENTA + "🗜️  ULTRA IMAGE COMPRESSOR & ZIP PACKAGER")
    print(Fore.WHITE + f" • Input Directory  : {source_dir}")
    print(Fore.WHITE + f" • Total Images     : {len(entries)}")
    print(Fore.WHITE + f" • Target Dimension : max {MAX_BOUNDING_BOX[0]}px (preserve ratio)")
    print(Fore.WHITE + f" • Output Archive   : {zip_filename}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 65)

    raw_bytes_total = 0
    compressed_bytes_total = 0
    written_count = 0

    with zipfile.ZipFile(zip_filename, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        with tqdm(
            entries,
            bar_format=f"{Fore.GREEN}{{l_bar}}{{bar}}{Fore.WHITE}| {{n_fmt}}/{{total_fmt}} [{{elapsed}}<{{remaining}}]{Style.RESET_ALL}"
        ) as pbar:
            for filename in pbar:
                src_path = os.path.join(source_dir, filename)
                raw_bytes_total += os.path.getsize(src_path)

                compressed_bytes = process_image(src_path)
                if compressed_bytes:
                    base_name, _ = os.path.splitext(filename)
                    archive_name = f"{base_name}.jpg"
                    
                    archive.writestr(archive_name, compressed_bytes)
                    compressed_bytes_total += len(compressed_bytes)
                    written_count += 1
                
                pbar.set_postfix_str(f"{Fore.YELLOW}Packed: {written_count}")

    ratio = (raw_bytes_total / compressed_bytes_total) if compressed_bytes_total > 0 else 1.0
    saved_pct = ((1.0 - (compressed_bytes_total / raw_bytes_total)) * 100.0) if raw_bytes_total > 0 else 0.0

    print(Fore.GREEN + Style.BRIGHT + "\n✔ Packaging Finished Successfully!")
    print(Fore.WHITE + f" • Uncompressed Total : {format_bytes(raw_bytes_total)}")
    print(Fore.GREEN + f" • Compressed Archive  : {format_bytes(compressed_bytes_total)}")
    print(Fore.YELLOW + Style.BRIGHT + f" • Space Savings       : {ratio:.1f}x smaller ({saved_pct:.1f}% reduced)\n")

if __name__ == "__main__":
    main()