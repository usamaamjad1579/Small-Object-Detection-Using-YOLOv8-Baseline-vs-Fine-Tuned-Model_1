"""
Step 2 (Task 1) - Baseline: COCO-pretrained YOLOv8n evaluated on VisDrone2019-DET
test-dev WITHOUT any fine-tuning. Predictions are cached in results/cache so that
04_evaluate.py re-uses exactly the same detections for the final comparison.

Usage: python scripts/02_baseline_eval.py --weights yolov8n.pt
"""
import argparse
import importlib.util
import json
import pickle
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts" / "04_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=1000)
    a = ap.parse_args()
    ds = ROOT / "datasets" / "VisDrone"
    gt = ev.load_gt(ds / "images" / "test", ds / "labels" / "test")
    cache = ROOT / "results" / "cache" / "preds_baseline.pkl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        preds = pickle.loads(cache.read_bytes())
    else:
        preds = ev.predict(YOLO(a.weights), gt, conf=0.001, max_det=a.max_det, imgsz=a.imgsz)
        cache.write_bytes(pickle.dumps(preds))
    res = {"weights": a.weights, "test_images": len(gt),
           "common": ev.common_metrics(gt, preds, ev.COCO2COMMON),
           "coco": ev.coco_eval(gt, preds, ev.COCO2COMMON)}
    op = ev.operating_point(gt, preds, ev.COCO2COMMON)
    op.pop("_tp_conf"); op.pop("_fp_conf")
    res["operating_point"] = op
    (ROOT / "results" / "baseline_metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res["common"].items() if k != "per_class"}, indent=2))
    print(res["coco"]["summary"])
