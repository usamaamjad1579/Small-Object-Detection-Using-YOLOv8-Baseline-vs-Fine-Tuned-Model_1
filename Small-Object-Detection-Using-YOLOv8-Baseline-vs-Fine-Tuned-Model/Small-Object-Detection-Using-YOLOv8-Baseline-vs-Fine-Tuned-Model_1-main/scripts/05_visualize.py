"""
Step 5 - Figures for the report.

* results/figures/detections/sample_XX.jpg : GT | baseline | fine-tuned (same 5+ test images)
* results/figures/confidence_comparison.png : confidence of TP / FP detections, both models
* results/figures/loss_curves.png            : train / val box, cls, dfl losses + val mAP
* results/figures/metrics_comparison.png     : bar chart baseline vs fine-tuned
* results/figures/size_density_comparison.png: recall by object size, mAP50 by scene density
* results/comparison_table.md                 : the comparison table (markdown)

Usage: python scripts/05_visualize.py
"""
import json
import pickle
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
COMMON = ["person", "bicycle", "car", "motor", "bus", "truck"]
VIS2COMMON = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 5, 8: 4, 9: 3}
COCO2COMMON = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}
COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72)]
C_BASE, C_FT = "#7f8c8d", "#2a6fdb"
SEED = 0


def draw(img, boxes, cls, conf=None, title=""):
    im = img.copy()
    for i, (b, c) in enumerate(zip(boxes, cls)):
        x1, y1, x2, y2 = map(int, b)
        col = COLORS[c % len(COLORS)]
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
        label = COMMON[c] + (f" {conf[i]:.2f}" if conf is not None else "")
        cv2.putText(im, label, (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (im.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(im, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def map_cls(cls, boxes, conf, mapping, thr=0.25):
    keep = np.array([c in mapping for c in cls], bool)
    if conf is not None:
        keep &= conf >= thr
    return np.array([mapping[c] for c in cls[keep]], int), boxes[keep], (conf[keep] if conf is not None else None)


def sample_detections(n=6):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts" / "04_evaluate.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    ds = ROOT / "datasets" / "VisDrone"
    gt = ev.load_gt(ds / "images" / "test", ds / "labels" / "test")
    pb = pickle.loads((RES / "cache" / "preds_baseline.pkl").read_bytes())
    pf = pickle.loads((RES / "cache" / "preds_finetuned.pkl").read_bytes())
    random.seed(SEED)
    # stratified pick: different crowd levels so both sparse and crowded scenes are shown
    names = sorted(gt, key=lambda k: len(gt[k]["cls"]))
    picks = [names[int(q * (len(names) - 1))] for q in np.linspace(0.15, 0.97, n)]
    out = FIG / "detections"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(picks, 1):
        g = gt[name]
        img = cv2.imread(g["path"])
        gc, gbx, _ = map_cls(g["cls"], g["boxes"], None, VIS2COMMON)
        bc, bbx, bcf = map_cls(pb[name]["cls"], pb[name]["boxes"], pb[name]["conf"], COCO2COMMON)
        fc, fbx, fcf = map_cls(pf[name]["cls"], pf[name]["boxes"], pf[name]["conf"], VIS2COMMON)
        panels = [draw(img, gbx, gc, None, f"Ground truth ({len(gc)} objects)"),
                  draw(img, bbx, bc, bcf, f"Baseline YOLOv8n ({len(bc)} det, conf>=0.25)"),
                  draw(img, fbx, fc, fcf, f"Fine-tuned YOLOv8n ({len(fc)} det, conf>=0.25)")]
        h = 540
        panels = [cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h)) for p in panels]
        cv2.imwrite(str(out / f"sample_{i:02d}_{Path(name).stem}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append({"image": name, "gt_objects": len(gc), "baseline_dets": len(bc),
                     "baseline_mean_conf": float(bcf.mean()) if len(bcf) else 0.0,
                     "finetuned_dets": len(fc), "finetuned_mean_conf": float(fcf.mean()) if len(fcf) else 0.0})
    pd.DataFrame(rows).to_csv(RES / "sample_detection_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def confidence_plot():
    d = pickle.loads((RES / "cache" / "conf_dists.pkl").read_bytes())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.linspace(0.25, 1, 31)
    for ax, (tag, col, title) in zip(axes, (("baseline", C_BASE, "Baseline (COCO-pretrained)"), ("finetuned", C_FT, "Fine-tuned on VisDrone"))):
        ax.hist(d[tag]["tp"], bins, color=col, alpha=0.9, label=f"True positives (n={len(d[tag]['tp'])})")
        ax.hist(d[tag]["fp"], bins, color="#e07b39", alpha=0.6, label=f"False positives (n={len(d[tag]['fp'])})")
        ax.set_title(title); ax.set_xlabel("confidence score"); ax.set_ylabel("detections")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Confidence scores of detections on test-dev (conf >= 0.25, IoU 0.5 matching)")
    fig.tight_layout(); fig.savefig(FIG / "confidence_comparison.png", dpi=150); plt.close(fig)


def loss_curves():
    csv = next((ROOT / "runs").rglob("results.csv"))
    df = pd.read_csv(csv); df.columns = [c.strip() for c in df.columns]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, k in zip(axes[:3], ("box_loss", "cls_loss", "dfl_loss")):
        ax.plot(df["epoch"], df[f"train/{k}"], "-o", ms=3, color=C_FT, label="train")
        ax.plot(df["epoch"], df[f"val/{k}"], "-o", ms=3, color="#e07b39", label="validation")
        ax.set_title(k); ax.set_xlabel("epoch"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ax = axes[3]
    ax.plot(df["epoch"], df["metrics/mAP50(B)"], "-o", ms=3, color=C_FT, label="val mAP50")
    ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], "-o", ms=3, color="#1b998b", label="val mAP50-95")
    ax.set_title("validation mAP"); ax.set_xlabel("epoch"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "loss_curves.png", dpi=150); plt.close(fig)


def comparison():
    m = json.loads((RES / "metrics_common.json").read_text())
    b, f = m["baseline"], m["finetuned"]
    rows = [("Precision", b["common"]["P"], f["common"]["P"]),
            ("Recall", b["common"]["R"], f["common"]["R"]),
            ("mAP@0.5", b["common"]["mAP50"], f["common"]["mAP50"]),
            ("mAP@0.5:0.95", b["common"]["mAP50-95"], f["common"]["mAP50-95"]),
            ("AP_small (COCO, area<32²)", b["coco"]["AP_small"], f["coco"]["AP_small"]),
            ("AP_medium (COCO)", b["coco"]["AP_medium"], f["coco"]["AP_medium"]),
            ("AP_large (COCO)", b["coco"]["AP_large"], f["coco"]["AP_large"]),
            ("Recall small objects @conf0.25", b["operating_point"]["recall_by_size"]["small"], f["operating_point"]["recall_by_size"]["small"]),
            ("False positives / image @conf0.25", b["operating_point"]["FP_per_image"], f["operating_point"]["FP_per_image"]),
            ("Inference time (ms/img, model only)", b["speed"]["inference_ms"], f["speed"]["inference_ms"]),
            ("End-to-end time (ms/img, pre+inf+post)", b["speed"]["total_ms"], f["speed"]["total_ms"]),
            ("FPS (end-to-end)", b["speed"]["FPS_end_to_end"], f["speed"]["FPS_end_to_end"])]
    md = ["| Metric | Baseline YOLOv8n (COCO) | Fine-tuned YOLOv8n (VisDrone) | Change |", "|---|---|---|---|"]
    for name, x, y in rows:
        md.append(f"| {name} | {x:.3f} | {y:.3f} | {y - x:+.3f} |")
    md += ["", "Per-class mAP@0.5 (common class space):", "",
           "| Class | GT instances | Baseline mAP50 | Fine-tuned mAP50 | Baseline R | Fine-tuned R |", "|---|---|---|---|---|---|"]
    for c in COMMON:
        bc, fc = b["common"]["per_class"].get(c), f["common"]["per_class"].get(c)
        if bc and fc:
            md.append(f"| {c} | {fc['instances']} | {bc['mAP50']:.3f} | {fc['mAP50']:.3f} | {bc['R']:.3f} | {fc['R']:.3f} |")
    md += ["", "Scene density (mAP@0.5 / Recall):", "", "| Scene group | Images | Baseline mAP50 | Fine-tuned mAP50 | Baseline R | Fine-tuned R |", "|---|---|---|---|---|---|"]
    for k in b["density"]:
        md.append(f"| {k} | {b['density'][k]['images']} | {b['density'][k]['mAP50']:.3f} | {f['density'][k]['mAP50']:.3f} | {b['density'][k]['R']:.3f} | {f['density'][k]['R']:.3f} |")
    (RES / "comparison_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    # bar chart: accuracy metrics
    labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "AP_small", "AP_medium", "AP_large"]
    bv = [b["common"]["P"], b["common"]["R"], b["common"]["mAP50"], b["common"]["mAP50-95"], b["coco"]["AP_small"], b["coco"]["AP_medium"], b["coco"]["AP_large"]]
    fv = [f["common"]["P"], f["common"]["R"], f["common"]["mAP50"], f["common"]["mAP50-95"], f["coco"]["AP_small"], f["coco"]["AP_medium"], f["coco"]["AP_large"]]
    x = np.arange(len(labels)); w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [3.2, 1]})
    ax = axes[0]
    r1 = ax.bar(x - w / 2, bv, w, color=C_BASE, label="Baseline (COCO-pretrained)")
    r2 = ax.bar(x + w / 2, fv, w, color=C_FT, label="Fine-tuned (VisDrone)")
    ax.bar_label(r1, fmt="%.3f", fontsize=8); ax.bar_label(r2, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, labels); ax.set_ylabel("score"); ax.legend(frameon=False)
    ax.set_title("Detection accuracy on VisDrone2019-DET test-dev (6 common classes)")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    r = ax.bar(["Baseline", "Fine-tuned"], [b["speed"]["FPS_end_to_end"], f["speed"]["FPS_end_to_end"]], color=[C_BASE, C_FT])
    ax.bar_label(r, fmt="%.1f"); ax.set_title("Speed (CPU, FPS)"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "metrics_comparison.png", dpi=150); plt.close(fig)

    # size + density
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    sizes = ["small", "medium", "large"]
    x = np.arange(3)
    ax = axes[0]
    r1 = ax.bar(x - w / 2, [b["operating_point"]["recall_by_size"][s] for s in sizes], w, color=C_BASE, label="Baseline")
    r2 = ax.bar(x + w / 2, [f["operating_point"]["recall_by_size"][s] for s in sizes], w, color=C_FT, label="Fine-tuned")
    ax.bar_label(r1, fmt="%.2f", fontsize=8); ax.bar_label(r2, fmt="%.2f", fontsize=8)
    gts = f["operating_point"]["gt_by_size"]
    ax.set_xticks(x, [f"{s}\n(n={gts[s]})" for s in sizes]); ax.set_title("Recall by object size (conf>=0.25, IoU 0.5)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    groups = list(b["density"])
    x = np.arange(len(groups))
    r1 = ax.bar(x - w / 2, [b["density"][g]["mAP50"] for g in groups], w, color=C_BASE, label="Baseline")
    r2 = ax.bar(x + w / 2, [f["density"][g]["mAP50"] for g in groups], w, color=C_FT, label="Fine-tuned")
    ax.bar_label(r1, fmt="%.3f", fontsize=8); ax.bar_label(r2, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, groups); ax.set_title("mAP@0.5 by scene density"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "size_density_comparison.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    comparison()
    confidence_plot()
    loss_curves()
    sample_detections()
    print("figures written to", FIG)
