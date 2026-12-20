"""
Step 4 - Evaluate the BASELINE (COCO-pretrained YOLOv8) and the FINE-TUNED
YOLOv8 on exactly the same VisDrone2019-DET test-dev images.

Why a "common class space"?
    The baseline yolov8n.pt predicts the 80 COCO classes, the fine-tuned model
    predicts the 10 VisDrone classes. To compare them fairly both the ground
    truth and the predictions of BOTH models are mapped onto the 6 categories
    that exist in both label sets:

        common      VisDrone classes             COCO classes
        person   <- pedestrian, people           person (0)
        bicycle  <- bicycle                      bicycle (1)
        car      <- car, van                     car (2)
        motor    <- motor                        motorcycle (3)
        bus      <- bus                          bus (5)
        truck    <- truck                        truck (7)

    tricycle / awning-tricycle have no COCO equivalent and are excluded from
    the common evaluation (GT and predictions). All other COCO classes
    predicted by the baseline are discarded.

Outputs (results/):
    metrics_common.json      P, R, mAP50, mAP50-95 (+ per class), COCO-style
                             AP_small / AP_medium / AP_large, speed, FPS,
                             crowded-vs-sparse and false-positive analysis
    finetuned_native10.json  Ultralytics model.val() on the 10 VisDrone classes
    cache/*.pkl              raw predictions (used by 05_visualize.py)

Usage:
    python scripts/04_evaluate.py --baseline yolov8n.pt --finetuned weights/best.pt
"""
import argparse
import contextlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

ROOT = Path(__file__).resolve().parents[1]
COMMON = ["person", "bicycle", "car", "motor", "bus", "truck"]
VIS2COMMON = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 5, 8: 4, 9: 3}   # 6,7 (tricycles) dropped
COCO2COMMON = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}
IOUV = np.linspace(0.5, 0.95, 10)
SEED = 0


def load_gt(img_dir: Path, lbl_dir: Path):
    gt = {}
    for img in sorted(img_dir.glob("*.jpg")):
        w, h = Image.open(img).size
        rows = np.loadtxt(lbl_dir / f"{img.stem}.txt", ndmin=2) if (lbl_dir / f"{img.stem}.txt").stat().st_size else np.zeros((0, 5))
        cls = rows[:, 0].astype(int)
        xc, yc, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1) if len(rows) else np.zeros((0, 4))
        gt[img.name] = {"path": str(img), "wh": (w, h), "cls": cls, "boxes": boxes}
    return gt


def predict(model, gt, conf, max_det, imgsz):
    preds = {}
    for i, (name, g) in enumerate(gt.items()):
        r = model.predict(g["path"], imgsz=imgsz, conf=conf, iou=0.7, max_det=max_det, verbose=False)[0]
        b = r.boxes
        preds[name] = {"boxes": b.xyxy.cpu().numpy(), "conf": b.conf.cpu().numpy(), "cls": b.cls.cpu().numpy().astype(int)}
        if i % 200 == 0:
            print(f"  {i}/{len(gt)}")
    return preds


def to_common(cls, boxes, conf, mapping):
    keep = np.array([c in mapping for c in cls], bool)
    out_cls = np.array([mapping[c] for c in cls[keep]], int)
    return out_cls, boxes[keep], (conf[keep] if conf is not None else None)


def match(pred_cls, gt_cls, iou):
    """Ultralytics-style greedy matching. iou: (n_gt, n_pred)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    iou = iou * (gt_cls[:, None] == pred_cls[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def common_metrics(gt, preds, pred_map, names_subset=None):
    """P / R / mAP in the common 6-class space over the given image names."""
    tps, confs, pcls, tcls = [], [], [], []
    for name in (names_subset or gt):
        g, p = gt[name], preds[name]
        gc, gb, _ = to_common(g["cls"], g["boxes"], None, VIS2COMMON)
        pc, pb, pf = to_common(p["cls"], p["boxes"], p["conf"], pred_map)
        tcls.append(gc)
        if len(pc) == 0:
            continue
        if len(gc):
            iou = box_iou(torch.tensor(gb, dtype=torch.float32), torch.tensor(pb, dtype=torch.float32)).numpy()
            tps.append(match(pc, gc, iou))
        else:
            tps.append(np.zeros((len(pc), len(IOUV)), bool))
        confs.append(pf)
        pcls.append(pc)
    tp, conf, pcl, tcl = (np.concatenate(x, 0) for x in (tps, confs, pcls, tcls))
    _, _, p, r, _, ap, uc, *_ = ap_per_class(tp, conf, pcl, tcl, names={i: n for i, n in enumerate(COMMON)})
    per_class = {COMMON[c]: {"P": float(p[k]), "R": float(r[k]), "mAP50": float(ap[k, 0]), "mAP50-95": float(ap[k].mean()),
                             "instances": int((tcl == c).sum())} for k, c in enumerate(uc)}
    return {"P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap[:, 0].mean()),
            "mAP50-95": float(ap.mean()), "instances": int(len(tcl)), "per_class": per_class}


def operating_point(gt, preds, pred_map, conf_thr=0.25, iou_thr=0.5):
    """TP / FP / FN at a deployment threshold (conf 0.25, IoU 0.5), by GT size."""
    tp = fp = 0
    size_hit = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}  # [detected, total]
    tp_conf, fp_conf = [], []
    for name, g in gt.items():
        p = preds[name]
        gc, gb, _ = to_common(g["cls"], g["boxes"], None, VIS2COMMON)
        pc, pb, pf = to_common(p["cls"], p["boxes"], p["conf"], pred_map)
        k = pf >= conf_thr
        pc, pb, pf = pc[k], pb[k], pf[k]
        if len(gc) and len(pc):
            iou = box_iou(torch.tensor(gb, dtype=torch.float32), torch.tensor(pb, dtype=torch.float32)).numpy()
            corr = match(pc, gc, iou)[:, 0]
            iou_c = iou * (gc[:, None] == pc[None, :])
            # which GT got matched (greedy, same rule as above at IoU 0.5)
            m = np.array(np.nonzero(iou_c >= iou_thr)).T
            if len(m):
                m = m[iou_c[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            gt_hit = np.zeros(len(gc), bool)
            if len(m):
                gt_hit[m[:, 0]] = True
        else:
            corr = np.zeros(len(pc), bool)
            gt_hit = np.zeros(len(gc), bool)
        tp += int(corr.sum())
        fp += int((~corr).sum())
        tp_conf += pf[corr].tolist()
        fp_conf += pf[~corr].tolist()
        area = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]) if len(gb) else np.zeros(0)
        for s, sel in (("small", area < 32 ** 2), ("medium", (area >= 32 ** 2) & (area < 96 ** 2)), ("large", area >= 96 ** 2)):
            size_hit[s][0] += int(gt_hit[sel].sum())
            size_hit[s][1] += int(sel.sum())
    n_gt = sum(v[1] for v in size_hit.values())
    return {"conf_threshold": conf_thr, "iou_threshold": iou_thr, "TP": tp, "FP": fp, "FN": n_gt - tp,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(n_gt, 1),
            "FP_per_image": fp / len(gt),
            "recall_by_size": {s: v[0] / max(v[1], 1) for s, v in size_hit.items()},
            "gt_by_size": {s: v[1] for s, v in size_hit.items()},
            "mean_conf_TP": float(np.mean(tp_conf)) if tp_conf else 0.0,
            "mean_conf_FP": float(np.mean(fp_conf)) if fp_conf else 0.0,
            "_tp_conf": tp_conf, "_fp_conf": fp_conf}


def coco_eval(gt, preds, pred_map):
    """COCO-style AP / AP_small / AP_medium / AP_large with pycocotools (maxDets up to 500)."""
    images, anns, dets, aid = [], [], [], 1
    for iid, (name, g) in enumerate(gt.items(), 1):
        images.append({"id": iid, "file_name": name, "width": g["wh"][0], "height": g["wh"][1]})
        gc, gb, _ = to_common(g["cls"], g["boxes"], None, VIS2COMMON)
        for c, b in zip(gc, gb):
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append({"id": aid, "image_id": iid, "category_id": int(c) + 1, "bbox": [float(b[0]), float(b[1]), float(w), float(h)],
                         "area": float(w * h), "iscrowd": 0})
            aid += 1
        p = preds[name]
        pc, pb, pf = to_common(p["cls"], p["boxes"], p["conf"], pred_map)
        for c, b, s in zip(pc, pb, pf):
            dets.append({"image_id": iid, "category_id": int(c) + 1, "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s)})
    coco = COCO()
    coco.dataset = {"images": images, "annotations": anns, "categories": [{"id": i + 1, "name": n} for i, n in enumerate(COMMON)]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        cdt = coco.loadRes(dets)
    E = COCOeval(coco, cdt, "bbox")
    E.params.maxDets = [10, 100, 500]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.evaluate(); E.accumulate(); E.summarize()
    s = E.stats
    return {"AP": s[0], "AP50": s[1], "AP75": s[2], "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5],
            "AR@500": s[8], "AR_small": s[9], "AR_medium": s[10], "AR_large": s[11], "summary": buf.getvalue()}


def measure_speed(model, paths, imgsz, n_warm=10):
    for p in paths[:n_warm]:
        model.predict(p, imgsz=imgsz, conf=0.25, verbose=False)
    pre = inf = post = 0.0
    t0 = time.perf_counter()
    for p in paths:
        s = model.predict(p, imgsz=imgsz, conf=0.25, verbose=False)[0].speed
        pre, inf, post = pre + s["preprocess"], inf + s["inference"], post + s["postprocess"]
    wall = (time.perf_counter() - t0) * 1000 / len(paths)
    n = len(paths)
    total = (pre + inf + post) / n
    return {"images": n, "preprocess_ms": pre / n, "inference_ms": inf / n, "postprocess_ms": post / n,
            "total_ms": total, "FPS_inference_only": 1000 / (inf / n), "FPS_end_to_end": 1000 / total,
            "wall_clock_ms_per_image_incl_jpeg_decode": wall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="yolov8n.pt")
    ap.add_argument("--finetuned", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--data", default=str(ROOT / "configs" / "visdrone.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--speed-images", type=int, default=300)
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)

    ds = ROOT / "datasets" / "VisDrone"
    gt = load_gt(ds / "images" / "test", ds / "labels" / "test")
    print(f"Test-dev images: {len(gt)}")
    cache = ROOT / "results" / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    models = {"baseline": (args.baseline, COCO2COMMON), "finetuned": (args.finetuned, VIS2COMMON)}
    out = {"test_images": len(gt), "imgsz": args.imgsz, "max_det": args.max_det, "common_classes": COMMON}
    conf_dists = {}
    speed_paths = [g["path"] for g in list(gt.values())[: args.speed_images]]
    for tag, (w, pmap) in models.items():
        model = YOLO(w)
        f = cache / f"preds_{tag}.pkl"
        if f.exists():
            preds = pickle.loads(f.read_bytes())
        else:
            print(f"[{tag}] predicting on test-dev ({w}) ...")
            preds = predict(model, gt, conf=0.001, max_det=args.max_det, imgsz=args.imgsz)
            f.write_bytes(pickle.dumps(preds))
        res = {"weights": str(w), "common": common_metrics(gt, preds, pmap), "coco": coco_eval(gt, preds, pmap)}
        op = operating_point(gt, preds, pmap)
        conf_dists[tag] = {"tp": op.pop("_tp_conf"), "fp": op.pop("_fp_conf")}
        res["operating_point"] = op
        # crowded vs sparse scenes (split by number of GT objects in the common space)
        counts = {n: len(to_common(g["cls"], g["boxes"], None, VIS2COMMON)[0]) for n, g in gt.items()}
        q1, q2 = np.percentile(list(counts.values()), [33.3, 66.7])
        groups = {f"sparse (<= {q1:.0f} obj)": [n for n, c in counts.items() if c <= q1],
                  f"medium ({q1:.0f}-{q2:.0f} obj)": [n for n, c in counts.items() if q1 < c <= q2],
                  f"crowded (> {q2:.0f} obj)": [n for n, c in counts.items() if c > q2]}
        res["density"] = {k: {"images": len(v), **{m: x for m, x in common_metrics(gt, preds, pmap, v).items() if m != "per_class"}}
                          for k, v in groups.items()}
        print(f"[{tag}] measuring speed on {len(speed_paths)} images ...")
        res["speed"] = measure_speed(model, speed_paths, args.imgsz)
        out[tag] = res
        print(json.dumps({k: v for k, v in res["common"].items() if k != "per_class"}, indent=1))
        print(res["coco"]["summary"])

    (ROOT / "results" / "metrics_common.json").write_text(json.dumps(out, indent=2, default=float))
    (cache / "conf_dists.pkl").write_bytes(pickle.dumps(conf_dists))

    # native 10-class evaluation of the fine-tuned model with Ultralytics' own validator
    m = YOLO(args.finetuned).val(data=args.data, split="test", imgsz=args.imgsz, batch=8, conf=0.001, iou=0.7,
                                  max_det=args.max_det, project=str(ROOT / "results"), name="finetuned_val_test",
                                  exist_ok=True, plots=True, workers=0)
    native = {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map,
              "per_class_mAP50-95": {m.names[c]: float(m.box.maps[c]) for c in range(len(m.names))},
              "speed_ms": m.speed}
    (ROOT / "results" / "finetuned_native10.json").write_text(json.dumps(native, indent=2, default=float))
    print(json.dumps(native, indent=2, default=float))


if __name__ == "__main__":
    main()
