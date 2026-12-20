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