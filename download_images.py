"""
download_images.py
High-speed parallel image harvester with strict 1:1 prompt-to-image guarantee.
Includes automated post-download deduplication, corruption pruning, and filename correction.
"""

import os
import re
import io
import sys
import json
import hashlib
import argparse
import requests
from requests.adapters import HTTPAdapter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from tqdm import tqdm
from colorama import init, Fore, Style

init(autoreset=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Thread-safe pooled HTTP session for high-concurrency downloads
SESSION = requests.Session()
adapter = HTTPAdapter(pool_connections=100, pool_maxsize=100, max_retries=1)
SESSION.mount("https://", adapter)
SESSION.mount("http://", adapter)
SESSION.headers.update(HEADERS)

def get_clean_basename(query: str) -> str:
    """Generates a clean, readable, collision-resistant filename base."""
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', query).strip('_').lower()
    if len(slug) > 100:
        h = hashlib.md5(query.encode('utf-8')).hexdigest()[:6]
        slug = f"{slug[:93]}_{h}"
    return slug

def get_bing_image_urls(query: str, pool_size: int = 5) -> list[str]:
    """Scrapes candidate full-res direct image URLs from Bing's async search."""
    found_urls = []
    for qft in ["+filterui:imagesize-large", ""]:
        url = "https://www.bing.com/images/async"
        params = {
            "q": query,
            "first": 0,
            "count": max(pool_size, 15),
            "mmasync": 1,
        }
        if qft:
            params["qft"] = qft

        try:
            resp = SESSION.get(url, params=params, timeout=5)
            if resp.status_code == 200:
                raw_html = resp.text.replace("&quot;", '"')
                matches = re.findall(r'"murl":\s*"(https?://[^"]+)"', raw_html)
                for m in matches:
                    clean_url = m.replace(r"\/", "/")
                    if clean_url not in found_urls:
                        found_urls.append(clean_url)
                    if len(found_urls) >= pool_size:
                        return found_urls
            if found_urls:
                return found_urls
        except Exception:
            pass
    return found_urls

def verify_and_save(raw_bytes: bytes, dest_path_without_ext: str) -> str | None:
    """Validates image integrity and true format, saving with the exact correct extension."""
    if len(raw_bytes) < 12288:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()  # Verify pixel buffer is not truncated or corrupted
            fmt = (img.format or "").upper()

        ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        ext = ext_map.get(fmt, ".jpg")
        final_path = f"{dest_path_without_ext}{ext}"

        with open(final_path, "wb") as f:
            f.write(raw_bytes)
        return final_path
    except Exception:
        return None

def worker_job(args_tuple) -> int:
    query, out_dir = args_tuple
    base_name = get_clean_basename(query)
    dest_stub = os.path.join(out_dir, base_name)

    # Skip download if a valid 1x image already exists for this prompt
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = f"{dest_stub}{ext}"
        if os.path.exists(candidate) and os.path.getsize(candidate) > 12288:
            return 1

    try:
        candidate_urls = get_bing_image_urls(query, pool_size=6)
        for url in candidate_urls:
            try:
                resp = SESSION.get(url, timeout=5)
                if resp.status_code == 200:
                    saved_path = verify_and_save(resp.content, dest_stub)
                    if saved_path:
                        return 1  # Exactly 1 image saved, finish prompt immediately
            except Exception:
                continue
    except Exception:
        pass

    return 0

def cleanup_directory(out_dir: str):
    """Prunes corrupted, empty, or duplicate images and fixes mismatched extensions."""
    print(Fore.CYAN + Style.BRIGHT + "\n" + "=" * 65)
    print(Fore.MAGENTA + "🧹 RUNNING POST-DOWNLOAD IMAGE SANITIZER & DEDUPLICATOR")
    print(Fore.CYAN + Style.BRIGHT + "=" * 65)

    valid_exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    entries = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.lower().endswith(valid_exts)]

    empty_removed = 0
    broken_removed = 0
    duplicates_removed = 0
    renamed_count = 0
    seen_hashes = set()

    for file_path in tqdm(entries, desc="Auditing images", bar_format=f"{Fore.GREEN}{{l_bar}}{{bar}}{Fore.WHITE}| {{n_fmt}}/{{total_fmt}} files{Style.RESET_ALL}"):
        if not os.path.exists(file_path):
            continue

        # 1. Remove empty or tracking-pixel stubs (< 12KB)
        if os.path.getsize(file_path) < 12288:
            os.remove(file_path)
            empty_removed += 1
            continue

        # 2. Check for broken or truncated files with PIL
        try:
            with Image.open(file_path) as img:
                img.load()
                actual_fmt = (img.format or "").upper()
        except Exception:
            try:
                os.remove(file_path)
                broken_removed += 1
            except Exception:
                pass
            continue

        # 3. Correct mismatched extensions
        ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        expected_ext = ext_map.get(actual_fmt, os.path.splitext(file_path)[1].lower())
        current_ext = os.path.splitext(file_path)[1].lower()

        active_path = file_path
        if current_ext != expected_ext and expected_ext:
            target_path = os.path.splitext(file_path)[0] + expected_ext
            if not os.path.exists(target_path):
                os.rename(file_path, target_path)
                active_path = target_path
                renamed_count += 1

        # 4. Remove duplicate images via SHA-256 hash
        try:
            with open(active_path, "rb") as f:
                content_hash = hashlib.sha256(f.read()).hexdigest()
            if content_hash in seen_hashes:
                os.remove(active_path)
                duplicates_removed += 1
            else:
                seen_hashes.add(content_hash)
        except Exception:
            pass

    print(Fore.GREEN + f"✔ Empty / Stub files removed    : {empty_removed}")
    print(Fore.GREEN + f"✔ Broken / Corrupted removed     : {broken_removed}")
    print(Fore.GREEN + f"✔ Identical duplicates removed   : {duplicates_removed}")
    print(Fore.GREEN + f"✔ Extensions corrected           : {renamed_count}")
    print(Fore.WHITE + Style.BRIGHT + f"✔ Final Unique Valid Images      : {len(seen_hashes)}\n")

def main():
    parser = argparse.ArgumentParser(description="High-Speed Image Harvester (Strictly 1 Image Per Prompt).")
    parser.add_argument("--queries", default="image_queries.json", help="Path to input JSON queries file")
    parser.add_argument("--out", default="downloaded_images", help="Target output folder")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads (default: 30)")
    args = parser.parse_args()

    if not os.path.exists(args.queries):
        print(Fore.RED + f"[!] Queries file '{args.queries}' missing. Run 'python build_manifests.py' first.")
        sys.exit(1)

    with open(args.queries, "r", encoding="utf-8") as f:
        queries = json.load(f)

    os.makedirs(args.out, exist_ok=True)

    print(Fore.CYAN + Style.BRIGHT + "=" * 65)
    print(Fore.MAGENTA + "⚡ PARALLEL IMAGE HARVESTER (1x IMAGE PER PROMPT)")
    print(Fore.WHITE + f" • Queries Source : {args.queries} ({len(queries)} prompts)")
    print(Fore.WHITE + f" • Target Rule    : Strictly 1x image per prompt")
    print(Fore.WHITE + f" • Concurrency    : {args.workers} Parallel Workers")
    print(Fore.WHITE + f" • Destination    : ./{args.out}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 65)

    payload = [(q, args.out) for q in queries]
    downloaded_count = 0

    with tqdm(
        total=len(payload),
        bar_format=f"{Fore.GREEN}{{l_bar}}{{bar}}{Fore.WHITE}| {{n_fmt}}/{{total_fmt}} queries [{{elapsed}}<{{remaining}}]{Style.RESET_ALL}"
    ) as pbar:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for status in executor.map(worker_job, payload):
                downloaded_count += status
                pbar.set_postfix_str(f"{Fore.YELLOW}Images: {downloaded_count}")
                pbar.update(1)

    # Perform automated post-download sanitation & deduplication sweep
    cleanup_directory(args.out)

if __name__ == "__main__":
    main()