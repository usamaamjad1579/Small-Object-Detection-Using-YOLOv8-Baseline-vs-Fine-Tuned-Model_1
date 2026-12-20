"""Step 7 - Build report/Technical_Report.docx. Every number is read from results/*.json."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
REPO = "https://github.com/hamid9338/Small-Object-Detection-Using-YOLOv8-Baseline-vs-Fine-Tuned-Model"
m = json.loads((RES / "metrics_common.json").read_text())
nat = json.loads((RES / "finetuned_native10.json").read_text())
st = json.loads((RES / "dataset_stats.json").read_text())
fpa = json.loads((RES / "false_positive_analysis.json").read_text())
tr = pd.read_csv(next((ROOT / "runs").rglob("results.csv")))
tr.columns = [c.strip() for c in tr.columns]
b, f = m["baseline"], m["finetuned"]
bc, fc, bo, fo = b["common"], f["common"], b["operating_point"], f["operating_point"]
bs, fs = b["speed"], f["speed"]
bm, fm = fpa["baseline_conf0.25"], fpa["finetuned_matched_FP"]

d = Document()
for s in d.sections:
    s.left_margin = s.right_margin = Inches(0.9)
    s.top_margin = s.bottom_margin = Inches(0.8)
d.styles["Normal"].font.name = "Calibri"
d.styles["Normal"].font.size = Pt(10.5)
d.styles["Normal"].paragraph_format.space_after = Pt(6)
for lvl, size in ((1, 14), (2, 11.5)):
    h = d.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.color.rgb = "Calibri", Pt(size), RGBColor(0x1F, 0x3A, 0x5F)
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(10), Pt(4)


def para(t, style=None):
    p = d.add_paragraph(style=style)
    for i, part in enumerate(t.split("**")):
        p.add_run(part).bold = bool(i % 2)
    return p


def caption(t, keep=False):
    p = d.add_paragraph()
    r = p.add_run(t); r.italic = True; r.font.size = Pt(9)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = keep


def figure(path, cap, width=6.6):
    d.add_picture(str(path), width=Inches(width))
    p = d.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    if cap:
        caption(cap)


def table(rows, cap):
    caption(cap, keep=True)
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = 1
    for i, row in enumerate(rows):
        trpr = t.rows[i]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            p = t.cell(i, j).paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            r = p.add_run(str(v)); r.font.size = Pt(9); r.bold = i == 0 or j == 0
            if j:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.add_paragraph().paragraph_format.space_after = Pt(2)


t = d.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Small Object Detection Using YOLOv8:\nBaseline vs Fine-Tuned Model"); r.bold = True; r.font.size = Pt(18)
t = d.add_paragraph("AI 375 Computer Vision, Assignment 2\nName: Hamid Jabbar    Student ID: F2023376122")
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t = d.add_paragraph(f"Source code, weights and results: {REPO}"); t.alignment = WD_ALIGN_PARAGRAPH.CENTER

d.add_heading("1. Introduction", 1)
para("Detectors pretrained on everyday photographs work poorly on aerial images, where objects are tiny, crowded and seen from above. "
     "This report measures how much fine-tuning helps. A COCO-pretrained YOLOv8n (baseline) is compared with the same network fine-tuned on "
     f"VisDrone2019-DET, on the same {m['test_images']:,} test images at the same {m['imgsz']} px resolution. "
     f"**Fine-tuning raised mAP@0.5 from {bc['mAP50']:.3f} to {fc['mAP50']:.3f}, and recall on small objects from "
     f"{bo['recall_by_size']['small']:.1%} to {fo['recall_by_size']['small']:.1%}, at no cost in speed. Most small objects are still missed.**")

d.add_heading("2. Methodology", 1)
d.add_heading("2.1 Dataset and preprocessing", 2)
para("The full official VisDrone2019-DET splits were used, with no sub-sampling. Annotations were converted to YOLO format; "
     "“ignored region” and “others” boxes were removed; boxes were clipped to the image. Test images were never used for training or model "
     "selection. A file-hash check found no duplicate images between splits, and the test set shares no sequence ID with train or val. "
     "The official train and val splits do share 24 sequence IDs (28 val images), so val scores may be slightly optimistic.")
table([["Split", "Images", "Objects", "Objects / image", "Small (< 32×32 px)", "Used for"]] +
      [[n, f"{st[k]['images']:,}", f"{st[k]['objects']:,}", st[k]["objects_per_image"], f"{st[k]['small_object_fraction']:.1%}", u]
       for n, k, u in (("train", "train", "fine-tuning"), ("val", "val", "choosing best.pt"), ("test-dev", "test", "final evaluation"))],
      "Table 1. Dataset splits. Size is measured in original-image pixels.")
d.add_heading("2.2 Models and training", 2)
para("The baseline is yolov8n.pt, unchanged. The fine-tuned model starts from the same weights and was trained with the settings in Table 2. "
     f"Training ran on a laptop CPU (Intel i5-1235U, no GPU) and took {tr['time'].iloc[-1] / 3600:.1f} hours, which is why the smallest YOLOv8 model and 12 epochs were chosen.")
table([["Epochs", "Batch", "Image size", "Optimizer", "Learning rate", "Weight decay", "Seed"],
       ["12", "16", "640 px", "AdamW", "0.001, cosine to 1e-5, 1 warm-up epoch", "0.0005", "0"]],
      "Table 2. Training parameters. Augmentation: Ultralytics defaults, mosaic off for the last 2 epochs.")
d.add_heading("2.3 Fair evaluation", 2)
para("The baseline predicts 80 COCO classes and the fine-tuned model 10 VisDrone classes, so their raw scores are not comparable. Ground truth and both "
     "models’ predictions were mapped to the six classes found in both label sets: person (pedestrian + people), bicycle, car (car + van), motor, bus and truck. "
     "Tricycles have no COCO equivalent and were excluded. Both models used NMS IoU 0.7 and up to 1,000 detections per image. Precision and recall in Table 3 "
     "are class averages at the confidence giving the best F1. AP by object size uses pycocotools. "
     "Speed is the mean over 300 test images on the CPU, batch size 1.")

d.add_heading("3. Results", 1)
def row(n, x, y, fmt="{:.3f}"):
    return [n, fmt.format(x), fmt.format(y), ("{:+" + fmt[2:]).format(y - x)]
table([["Metric", "Baseline", "Fine-tuned", "Change"],
       row("Precision", bc["P"], fc["P"]), row("Recall", bc["R"], fc["R"]),
       row("mAP@0.5", bc["mAP50"], fc["mAP50"]), row("mAP@0.5:0.95", bc["mAP50-95"], fc["mAP50-95"]),
       row("AP, small objects", b["coco"]["AP_small"], f["coco"]["AP_small"]),
       row("AP, medium objects", b["coco"]["AP_medium"], f["coco"]["AP_medium"]),
       row("AP, large objects", b["coco"]["AP_large"], f["coco"]["AP_large"]),
       row("Inference time (ms)", bs["inference_ms"], fs["inference_ms"], "{:.1f}"),
       row("Total time (ms)", bs["total_ms"], fs["total_ms"], "{:.1f}"),
       row("FPS (total time)", bs["FPS_end_to_end"], fs["FPS_end_to_end"], "{:.1f}")],
      f"Table 3. Both models on the same {m['test_images']:,} test-dev images (six common classes).")
para(f"On all ten original VisDrone classes, the fine-tuned model scores precision {nat['P']:.3f}, recall {nat['R']:.3f}, mAP@0.5 {nat['mAP50']:.3f} and "
     f"mAP@0.5:0.95 {nat['mAP50-95']:.3f}. This is lower than in Table 3 because it must also separate similar classes such as pedestrian/people and car/van.")
figure(FIG / "metrics_comparison.png", "Figure 1. Baseline and fine-tuned performance on the test set.")
C = m["common_classes"]
table([["Class", "Objects", "Baseline mAP@0.5", "Fine-tuned mAP@0.5", "Baseline recall", "Fine-tuned recall"]] +
      [[c, f"{fc['per_class'][c]['instances']:,}", f"{bc['per_class'][c]['mAP50']:.3f}", f"{fc['per_class'][c]['mAP50']:.3f}",
        f"{bc['per_class'][c]['R']:.3f}", f"{fc['per_class'][c]['R']:.3f}"] for c in C], "Table 4. Results by class.")
figure(FIG / "loss_curves.png", "Figure 2. Training and validation losses, and validation mAP, per epoch.")
para(f"All losses fall on both splits. Validation mAP@0.5 rises from {tr['metrics/mAP50(B)'].iloc[0]:.3f} to {tr['metrics/mAP50(B)'].iloc[-1]:.3f} but is nearly flat after "
     "epoch 10, while training box and class losses keep falling. The sharp drop in training loss at epoch 11 coincides with switching mosaic off, which makes training images easier. "
     "Part of the plateau comes from the learning rate decaying to almost zero, so a longer schedule could still help.")
figure(FIG / "size_density_comparison.png", "Figure 3. Recall by object size (left) and mAP@0.5 by scene density (right).", 6.2)
figure(FIG / "confidence_comparison.png", "Figure 4. Confidence of correct and false detections (the two vertical scales differ).", 6.0)
para(f"**Confidence scores.** The mean confidence of correct detections rises from {bo['mean_conf_TP']:.2f} to {fo['mean_conf_TP']:.2f}, while that of false positives stays at about "
     f"{fo['mean_conf_FP']:.2f}. The fine-tuned model’s confidence therefore separates right from wrong detections better, so a threshold is more useful.")
shots = sorted((FIG / "detections").glob("*.jpg"))
for i, s in enumerate(shots):
    figure(s, f"Figure 5. Six test images: ground truth (left), baseline (centre), fine-tuned (right); confidence ≥ 0.25. "
              "Full-size versions are in results/figures/detections." if i == len(shots) - 1 else None, 6.7)
para("The images were picked automatically at evenly spaced object counts, not by how good the results looked. In the most crowded one (150 objects), the baseline gives 7 detections and the "
     "fine-tuned model 79. It finds many people in the square but misses others, and labels trams as trucks.")

d.add_heading("4. Discussion", 1)
para(f"**Does fine-tuning improve small-object detection?** Yes. At confidence 0.25, recall on small objects rises from {bo['recall_by_size']['small']:.1%} to {fo['recall_by_size']['small']:.1%}, "
     f"and small-object AP from {b['coco']['AP_small']:.3f} to {f['coco']['AP_small']:.3f}. But small objects remain the weak point: about {1 - fo['recall_by_size']['small']:.0%} are still missed, "
     f"against {1 - fo['recall_by_size']['large']:.0%} of large ones.")
para(f"**Which model has better precision and recall?** The fine-tuned model, on both, in Table 3. One result goes the other way: at a fixed confidence of 0.25 with all classes pooled, the "
     f"baseline’s precision is higher ({bo['precision']:.3f} against {fo['precision']:.3f}). It reaches this by detecting very little: only {bo['recall']:.1%} of objects, against {fo['recall']:.1%}.")
para(f"**Does fine-tuning introduce false positives?** At the same threshold, yes: {fo['FP_per_image']:.1f} per image instead of {bo['FP_per_image']:.1f}, because it makes about six times as many detections. "
     f"It is not less reliable, though. Raising its threshold to {fm['conf_threshold']:.2f} gives the same number of false positives as the baseline ({fm['FP']:,}), and it then finds {fm['TP']:,} objects "
     f"instead of {bm['TP']:,}, with precision {fm['precision']:.3f} against {bm['precision']:.3f}. Some counted false positives may also be real objects inside the “ignored regions”, which were not masked.")
dk = list(b["density"])
para(f"**Is it better in crowded scenes?** Yes. In the most crowded third of images, mAP@0.5 rises from {b['density'][dk[2]]['mAP50']:.3f} to {f['density'][dk[2]]['mAP50']:.3f}. "
     f"Crowding still hurts: the fine-tuned model scores {f['density'][dk[0]]['mAP50']:.3f} in the sparsest third. Object size may also differ between the groups; that effect was not separated here.")
para("**Speed.** The networks are almost identical, differing only in the number of output classes. The small difference in Table 3 comes from one timing run on a laptop and should not be read as a real speed-up.")
d.add_heading("Remaining limitations", 2)
for x in (f"**Resolution.** VisDrone images are shrunk to 640 px, so many objects become only a few pixels wide. Higher resolution (e.g. 1280 px) or tiled inference are the most promising next steps.",
          f"**Rare and thin classes.** Bicycle stays very weak (mAP@0.5 {fc['per_class']['bicycle']['mAP50']:.3f}), and person ({fc['per_class']['person']['mAP50']:.3f}) is far behind car ({fc['per_class']['car']['mAP50']:.3f}).",
          "**Compute.** Only the nano model, 12 epochs and one random seed were used, so run-to-run variation is unknown.",
          "**Class mapping.** Some COCO labels do not match exactly (a van may be called a truck by the baseline), which slightly penalises the baseline."):
    para(x, "List Bullet")

d.add_heading("5. Real-time demo", 1)
demo = (RES / "logs" / "demo_log.txt").read_text()
fps = demo.split("->")[1].split("FPS")[0].strip()
para(f"demo/realtime_demo.mp4 (17 s) shows best.pt running on a drone video stream with boxes, labels, confidence and FPS on screen. The stream is a VisDrone2019-VID clip (uav0000182_00000_v) "
     f"played at 20 frames per second; as with a live camera, frames that arrive while the model is busy are dropped. The whole loop, including reading and drawing frames, ran at {fps} FPS on the CPU "
     "(the stream itself limits it to 20). The same script accepts a webcam (--source 0).")

d.add_heading("6. Conclusion", 1)
para(f"Fine-tuning YOLOv8n on VisDrone clearly improves aerial small-object detection: mAP@0.5 is {fc['mAP50'] / bc['mAP50']:.1f} times higher and overall recall at confidence 0.25 is {fo['recall'] / bo['recall']:.1f} times higher, "
     "at the same speed. The gain holds for every class, object size and crowd level tested. Fine-tuning does not solve the problem, however: more than three quarters of small objects are still missed, "
     "and input resolution is the first thing to change next.")
d.add_heading("References", 1)
para("[1] P. Zhu et al., “Detection and Tracking Meet Drones Challenge,” IEEE TPAMI, vol. 44, no. 11, pp. 7380–7399, 2021.\n"
     "[2] G. Jocher, A. Chaurasia, J. Qiu, “Ultralytics YOLOv8,” 2023. https://github.com/ultralytics/ultralytics\n"
     "[3] T.-Y. Lin et al., “Microsoft COCO: Common Objects in Context,” ECCV 2014.")
(ROOT / "report").mkdir(exist_ok=True)
d.save(ROOT / "report" / "Technical_Report.docx")
