# """
# scrape_youtube.py
# Asynchronously harvests YouTube metadata for Grateful Dead video queries using yt-dlp.
# """

# import os
# import sys
# import json
# import time
# import argparse
# from concurrent.futures import ThreadPoolExecutor
# import yt_dlp
# from tqdm import tqdm
# from colorama import init, Fore, Style

# init(autoreset=True)

# def format_duration(seconds: float | int | None) -> str:
#     if not seconds:
#         return "Unknown"
#     try:
#         s = int(seconds)
#         h = s // 3600
#         m = (s % 3600) // 60
#         sec = s % 60
#         return f"{h:02d}:{m:02d}:{sec:02d}" if h > 0 else f"{m:02d}:{sec:02d}"
#     except (ValueError, TypeError):
#         return "Unknown"

# def query_youtube(args_tuple) -> list[dict]:
#     query, results_per_query = args_tuple
#     time.sleep(0.2)

#     ydl_opts = {
#         'extract_flat': True,
#         'quiet': True,
#         'no_warnings': True,
#         'skip_download': True,
#         'noplaylist': True,
#     }

#     hits = []
#     try:
#         with yt_dlp.YoutubeDL(ydl_opts) as ydl:
#             data = ydl.extract_info(f"ytsearch{results_per_query}:{query}", download=False)
#             if data and "entries" in data:
#                 for entry in data["entries"]:
#                     if not entry:
#                         continue
                    
#                     vid_id = entry.get("id")
#                     url = entry.get("url")
                    
#                     if url and url.startswith("http"):
#                         final_url = url
#                     elif vid_id:
#                         final_url = f"https://www.youtube.com/watch?v={vid_id}"
#                     else:
#                         continue

#                     duration_sec = entry.get("duration")
#                     hits.append({
#                         "id": vid_id,
#                         "url": final_url,
#                         "title": entry.get("title", "Unknown Title"),
#                         "duration_seconds": duration_sec,
#                         "duration_formatted": format_duration(duration_sec),
#                         "view_count": entry.get("view_count", 0),
#                         "uploader": entry.get("uploader") or entry.get("channel", "Unknown"),
#                         "matched_query": query
#                     })
#     except Exception:
#         pass

#     return hits

# def main():
#     parser = argparse.ArgumentParser(description="YouTube metadata scraper via yt-dlp flat-search.")
#     parser.add_argument("--queries", default="youtube_queries.json", help="Path to video queries JSON")
#     parser.add_argument("--out", default="youtube_metadata.json", help="Target output JSON")
#     parser.add_argument("--limit", type=int, default=5, help="Top matches per query (default: 5)")
#     parser.add_argument("--workers", type=int, default=4, help="Worker threads (default: 4)")
#     args = parser.parse_args()

#     if not os.path.exists(args.queries):
#         print(Fore.RED + f"[!] Queries file '{args.queries}' missing. Run 'python build_manifests.py' first.")
#         sys.exit(1)

#     with open(args.queries, "r", encoding="utf-8") as f:
#         queries = json.load(f)

#     print(Fore.CYAN + Style.BRIGHT + "=" * 65)
#     print(Fore.MAGENTA + "📺 YOUTUBE METADATA EXTRACTOR (yt-dlp)")
#     print(Fore.WHITE + f" • Queries Source : {args.queries} ({len(queries)} prompts)")
#     print(Fore.WHITE + f" • Pull Limit     : Top {args.limit} matches/query")
#     print(Fore.WHITE + f" • Concurrency    : {args.workers} workers")
#     print(Fore.WHITE + f" • Destination    : {args.out}")
#     print(Fore.CYAN + Style.BRIGHT + "=" * 65)

#     deduped_registry = {}
#     payload = [(q, args.limit) for q in queries]

#     with tqdm(
#         total=len(payload),
#         bar_format=f"{Fore.GREEN}{{l_bar}}{{bar}}{Fore.WHITE}| {{n_fmt}}/{{total_fmt}} queries [{{elapsed}}<{{remaining}}]{Style.RESET_ALL}"
#     ) as pbar:
#         with ThreadPoolExecutor(max_workers=args.workers) as executor:
#             for batch in executor.map(query_youtube, payload):
#                 for item in batch:
#                     vid_id = item["id"]
#                     if vid_id in deduped_registry:
#                         if item["matched_query"] not in deduped_registry[vid_id]["matched_queries"]:
#                             deduped_registry[vid_id]["matched_queries"].append(item["matched_query"])
#                     else:
#                         deduped_registry[vid_id] = {
#                             "title": item["title"],
#                             "url": item["url"],
#                             "duration_seconds": item["duration_seconds"],
#                             "duration_formatted": item["duration_formatted"],
#                             "view_count": item["view_count"],
#                             "uploader": item["uploader"],
#                             "matched_queries": [item["matched_query"]]
#                         }
                
#                 pbar.set_postfix_str(f"{Fore.YELLOW}Unique: {len(deduped_registry)}")
#                 pbar.update(1)

#     # Sort descending by view count
#     final_list = list(deduped_registry.values())
#     final_list.sort(key=lambda x: (x.get("view_count") or 0), reverse=True)

#     with open(args.out, "w", encoding="utf-8") as f:
#         json.dump(final_list, f, indent=2, ensure_ascii=False)

#     total_hours = sum(v["duration_seconds"] for v in final_list if v["duration_seconds"]) / 3600.0

#     print(Fore.GREEN + Style.BRIGHT + f"\n✔ Complete! Saved {len(final_list)} unique records into '{args.out}'.")
#     print(Fore.WHITE + f" • Cataloged Footage : {total_hours:.1f} Total Hours\n")

# if __name__ == "__main__":
#     main()


"""
scrape_youtube.py
Asynchronously harvests YouTube metadata for Grateful Dead video queries using yt-dlp.
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import yt_dlp
from tqdm import tqdm
from colorama import init, Fore, Style

init(autoreset=True)

def format_duration(seconds: float | int | None) -> str:
    if not seconds:
        return "Unknown"
    try:
        s = int(seconds)
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        return f"{h:02d}:{m:02d}:{sec:02d}" if h > 0 else f"{m:02d}:{sec:02d}"
    except (ValueError, TypeError):
        return "Unknown"

def query_youtube(args_tuple) -> list[dict]:
    query, results_per_query = args_tuple
    time.sleep(0.2)

    ydl_opts = {
        'extract_flat': True,
        'quiet': True,
        'no_warnings': True,
        'skip_download': True,
        'noplaylist': True,
    }

    hits = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            data = ydl.extract_info(f"ytsearch{results_per_query}:{query}", download=False)
            if data and "entries" in data:
                for entry in data["entries"]:
                    if not entry:
                        continue
                    
                    vid_id = entry.get("id")
                    url = entry.get("url")
                    
                    if url and url.startswith("http"):
                        final_url = url
                    elif vid_id:
                        final_url = f"https://www.youtube.com/watch?v={vid_id}"
                    else:
                        continue

                    duration_sec = entry.get("duration")
                    hits.append({
                        "id": vid_id,
                        "url": final_url,
                        "title": entry.get("title", "Unknown Title"),
                        "duration_seconds": duration_sec,
                        "duration_formatted": format_duration(duration_sec),
                        "view_count": entry.get("view_count", 0),
                        "uploader": entry.get("uploader") or entry.get("channel", "Unknown"),
                        "matched_query": query
                    })
    except Exception:
        pass

    return hits

def main():
    parser = argparse.ArgumentParser(description="YouTube metadata scraper via yt-dlp flat-search.")
    parser.add_argument("--queries", default="youtube_queries.json", help="Path to video queries JSON")
    parser.add_argument("--out", default="youtube_metadata.json", help="Target output JSON")
    parser.add_argument("--limit", type=int, default=5, help="Top matches per query (default: 5)")
    parser.add_argument("--workers", type=int, default=4, help="Worker threads (default: 4)")
    args = parser.parse_args()

    if not os.path.exists(args.queries):
        print(Fore.RED + f"[!] Queries file '{args.queries}' missing. Run 'python build_manifests.py' first.")
        sys.exit(1)

    with open(args.queries, "r", encoding="utf-8") as f:
        queries = json.load(f)

    print(Fore.CYAN + Style.BRIGHT + "=" * 65)
    print(Fore.MAGENTA + "📺 YOUTUBE METADATA EXTRACTOR (yt-dlp)")
    print(Fore.WHITE + f" • Queries Source : {args.queries} ({len(queries)} prompts)")
    print(Fore.WHITE + f" • Pull Limit     : Top {args.limit} matches/query")
    print(Fore.WHITE + f" • Concurrency    : {args.workers} workers")
    print(Fore.WHITE + f" • Destination    : {args.out}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 65)

    deduped_registry = {}
    payload = [(q, args.limit) for q in queries]

    with tqdm(
        total=len(payload),
        bar_format=f"{Fore.GREEN}{{l_bar}}{{bar}}{Fore.WHITE}| {{n_fmt}}/{{total_fmt}} queries [{{elapsed}}<{{remaining}}]{Style.RESET_ALL}"
    ) as pbar:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for batch in executor.map(query_youtube, payload):
                for item in batch:
                    vid_id = item["id"]
                    if vid_id in deduped_registry:
                        if item["matched_query"] not in deduped_registry[vid_id]["matched_queries"]:
                            deduped_registry[vid_id]["matched_queries"].append(item["matched_query"])
                    else:
                        deduped_registry[vid_id] = {
                            "title": item["title"],
                            "url": item["url"],
                            "duration_seconds": item["duration_seconds"],
                            "duration_formatted": item["duration_formatted"],
                            "view_count": item["view_count"],
                            "uploader": item["uploader"],
                            "matched_queries": [item["matched_query"]]
                        }
                
                pbar.set_postfix_str(f"{Fore.YELLOW}Unique: {len(deduped_registry)}")
                pbar.update(1)

    # Sort descending by view count
    final_list = list(deduped_registry.values())
    final_list.sort(key=lambda x: (x.get("view_count") or 0), reverse=True)

    # Add sequential 'idx' as the very first key for each dictionary record
    indexed_final_list = []
    for idx, item in enumerate(final_list):
        indexed_item = {"idx": idx, **item}
        indexed_final_list.append(indexed_item)
    final_list = indexed_final_list

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_list, f, indent=2, ensure_ascii=False)

    total_hours = sum(v["duration_seconds"] for v in final_list if v["duration_seconds"]) / 3600.0

    print(Fore.GREEN + Style.BRIGHT + f"\n✔ Complete! Saved {len(final_list)} unique records into '{args.out}'.")
    print(Fore.WHITE + f" • Cataloged Footage : {total_hours:.1f} Total Hours\n")

if __name__ == "__main__":
    main()