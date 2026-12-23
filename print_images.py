import sys
from pathlib import Path
from PIL import Image

if len(sys.argv) < 2:
    sys.exit(1)

target_dir = Path(sys.argv[1])
if not target_dir.is_dir():
    sys.exit(1)

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.tiff'}

image_files = sorted(
    [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS],
    key=lambda p: p.name.lower()
)

print("(SORTED ALPHABETICALLTY STARTING AT IDX 0 )")

idx = 0
for file_path in image_files:
    try:
        with Image.open(file_path) as img:
            w, h = img.size
            print(f"{idx}. {file_path.name} {w}x{h}")
            idx += 1
    except Exception:
        continue