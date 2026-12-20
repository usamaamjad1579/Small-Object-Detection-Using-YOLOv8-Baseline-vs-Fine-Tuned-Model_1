"""
Step 0 - Download the official VisDrone2019-DET splits (Task 1: object detection in images).
Mirror: Ultralytics GitHub release assets (identical archives to the official VisDrone
Google-Drive links in https://github.com/VisDrone/VisDrone-Dataset).
    train    1.55 GB  (6,471 images)
    val      0.08 GB  (548 images)
    test-dev 0.31 GB  (1,610 images, ground truth public)
Usage: python scripts/00_download_dataset.py
"""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/{}.zip"

if __name__ == "__main__":
    raw = ROOT / "datasets" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("VisDrone2019-DET-train", "VisDrone2019-DET-val", "VisDrone2019-DET-test-dev"):
        dst = raw / f"{name}.zip"
        if not dst.exists():
            print("Downloading", name)
            urllib.request.urlretrieve(URL.format(name), dst)
    print("done ->", raw)
