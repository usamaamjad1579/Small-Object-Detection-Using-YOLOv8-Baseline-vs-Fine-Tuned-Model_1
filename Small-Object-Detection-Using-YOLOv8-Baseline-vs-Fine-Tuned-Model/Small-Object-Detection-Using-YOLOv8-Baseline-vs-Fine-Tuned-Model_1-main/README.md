# Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model

AI 375 Computer Vision, Assignment 2. A COCO-pretrained YOLOv8n (baseline) is compared with the same model
fine-tuned on **VisDrone2019-DET**, on the same 1,610 test-dev images at 640 px.

**Result:** fine-tuning raises mAP@0.5 from 0.059 to 0.283 and recall on small objects from 1.3% to 22.4%, at the same speed.
About 78% of small objects are still missed.

![Comparison](results/figures/metrics_comparison.png)

| | |
|---|---|
| Report | [PDF](report/Technical_Report.pdf), [Word](report/Technical_Report.docx) |
| Demo video (17 s) | [demo/realtime_demo.mp4](demo/realtime_demo.mp4) |
| Fine-tuned weights | [weights/best.pt](weights/best.pt) |
| Training configuration | [configs/train_config.yaml](configs/train_config.yaml) |
| Dataset, environment, steps to reproduce | [README.txt](README.txt) |
| Console output of every step | [results/logs](results/logs) |

## Results

Both models are scored on the six classes shared by COCO and VisDrone. Times are for a laptop CPU (no GPU).

| Metric | Baseline YOLOv8n (COCO) | Fine-tuned YOLOv8n (VisDrone) | Change |
|---|---|---|---|
| Precision | 0.226 | 0.443 | +0.217 |
| Recall | 0.073 | 0.299 | +0.226 |
| mAP@0.5 | 0.059 | 0.283 | +0.225 |
| mAP@0.5:0.95 | 0.032 | 0.160 | +0.128 |
| AP_small (COCO, area<32²) | 0.009 | 0.058 | +0.049 |
| AP_medium (COCO) | 0.069 | 0.244 | +0.175 |
| AP_large (COCO) | 0.206 | 0.402 | +0.196 |
| Recall small objects @conf0.25 | 0.013 | 0.224 | +0.211 |
| False positives / image @conf0.25 | 1.276 | 9.143 | +7.867 |
| Inference time (ms/img, model only) | 46.016 | 40.721 | -5.295 |
| End-to-end time (ms/img, pre+inf+post) | 49.327 | 43.799 | -5.528 |
| FPS (end-to-end) | 20.273 | 22.832 | +2.559 |

Per-class mAP@0.5 (common class space):

| Class | GT instances | Baseline mAP50 | Fine-tuned mAP50 | Baseline R | Fine-tuned R |
|---|---|---|---|---|---|
| person | 27382 | 0.078 | 0.168 | 0.082 | 0.173 |
| bicycle | 1302 | 0.001 | 0.019 | 0.002 | 0.018 |
| car | 33845 | 0.196 | 0.660 | 0.210 | 0.663 |
| motor | 5845 | 0.010 | 0.155 | 0.010 | 0.180 |
| bus | 2940 | 0.022 | 0.430 | 0.041 | 0.448 |
| truck | 2659 | 0.045 | 0.268 | 0.094 | 0.312 |

Scene density (mAP@0.5 / Recall):

| Scene group | Images | Baseline mAP50 | Fine-tuned mAP50 | Baseline R | Fine-tuned R |
|---|---|---|---|---|---|
| sparse (<= 25 obj) | 541 | 0.076 | 0.353 | 0.092 | 0.361 |
| medium (25-47 obj) | 544 | 0.057 | 0.293 | 0.070 | 0.303 |
| crowded (> 47 obj) | 525 | 0.056 | 0.258 | 0.067 | 0.280 |

## Sample detections (ground truth, baseline, fine-tuned)

![Sample](results/figures/detections/sample_06_9999938_00000_d_0000106.jpg)

More in [results/figures/detections](results/figures/detections).
