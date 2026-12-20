"""
Step 3 - Fine-tune YOLOv8n (COCO-pretrained) on VisDrone2019-DET-train.

The validation split (VisDrone2019-DET-val) is used ONLY for monitoring and
for selecting best.pt (Ultralytics keeps the epoch with the best fitness =
0.1*mAP50 + 0.9*mAP50-95 on val). The test-dev split is never touched here.

All hyper-parameters are read from configs/train_config.yaml so the exact run
can be reproduced:
    python scripts/03_train.py --cfg configs/train_config.yaml
"""
import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(ROOT / "configs" / "train_config.yaml"))
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run from last.pt")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.cfg).read_text())
    run_dir = ROOT / cfg["project"] / cfg["name"]
    if args.resume and (run_dir / "weights" / "last.pt").exists():
        YOLO(run_dir / "weights" / "last.pt").train(resume=True)
    else:
        model = YOLO(cfg.pop("model"))
        cfg["data"] = str(ROOT / cfg["data"])
        cfg["project"] = str(ROOT / cfg["project"])
        model.train(**cfg)

    best = run_dir / "weights" / "best.pt"
    (ROOT / "weights").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "weights" / "best.pt")
    print(f"best.pt copied to {ROOT / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
