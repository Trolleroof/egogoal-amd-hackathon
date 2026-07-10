"""Download penalty-kick goalkeeper videos for the imitation dataset.

Reads a list of YouTube URLs (one per line, ``#`` comments allowed) from
``data/video_urls.txt`` and downloads each clip into ``data/videos/`` using
yt-dlp. Already-downloaded clips are skipped so the script is safe to re-run.

Usage:
    python src/download_videos.py                 # use data/video_urls.txt
    python src/download_videos.py URL [URL ...]   # download specific URLs
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
URL_LIST = DATA_DIR / "video_urls.txt"

# Cap resolution to keep files small and pose estimation fast; 720p is plenty
# for whole-body pose extraction.
FORMAT = "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]"


def read_urls() -> list[str]:
    if not URL_LIST.exists():
        return []
    urls = []
    for line in URL_LIST.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            urls.append(line)
    return urls


def download(url: str) -> bool:
    cmd = [
        "yt-dlp",
        "-f", FORMAT,
        "--merge-output-format", "mp4",
        "--no-playlist",
        "--download-archive", str(VIDEO_DIR / "downloaded.txt"),
        "-o", str(VIDEO_DIR / "%(id)s.%(ext)s"),
        url,
    ]
    print(f"downloading {url}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def main() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    urls = sys.argv[1:] or read_urls()
    if not urls:
        print(f"no urls found; add YouTube links to {URL_LIST}")
        print("(one per line, '#' comments allowed) or pass URLs as arguments")
        sys.exit(1)

    ok = 0
    for url in urls:
        if download(url):
            ok += 1
        else:
            print(f"failed: {url}")

    print(f"downloaded {ok}/{len(urls)} clips into {VIDEO_DIR}")


if __name__ == "__main__":
    main()
