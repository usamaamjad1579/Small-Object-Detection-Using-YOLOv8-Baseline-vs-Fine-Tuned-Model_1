AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model (VisDrone2019-DET)
====================================================================================

1. DATASET
----------
VisDrone2019-DET (Task 1: object detection in images), AISKYEYE team, Tianjin University.
  Source:  https://github.com/VisDrone/VisDrone-Dataset  (also on Kaggle: banuprasadb/visdrone-dataset)
  Archives used (identical copies hosted on the Ultralytics GitHub release page,
  downloaded by scripts/00_download_dataset.py):
      VisDrone2019-DET-train.zip     1.55 GB
      VisDrone2019-DET-val.zip       0.08 GB
      VisDrone2019-DET-test-dev.zip  0.31 GB   (ground truth is public)

  Split usage (no duplicate images between splits, checked by file hash; test shares no
  sequence ID with train/val, while the official train and val share 24 sequence IDs):
      split      source                        images   objects   small (<32x32 px)
      train      VisDrone2019-DET-train          6,471   343,204   60.5 %   -> fine-tuning
      val        VisDrone2019-DET-val              548    38,759   68.6 %   -> monitoring + best.pt selection
      test       VisDrone2019-DET-test-dev       1,610    75,102   67.7 %   -> final evaluation of BOTH models
  The full official splits are used (no sub-sampling). Test data is never used for training
  or model selection. Full statistics: results/dataset_stats.json

  10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor

2. PREPROCESSING (scripts/01_prepare_dataset.py)
------------------------------------------------
  * VisDrone annotation  x,y,w,h,score,category,truncation,occlusion  ->  YOLO  cls xc yc w h (normalised).
  * Boxes with score==0 / category 0 ("ignored regions") and category 11 ("others") are removed
    (official VisDrone convention); categories 1..10 -> class ids 0..9.
  * Boxes are clipped to the image border; zero-area boxes dropped.
  * No resizing is done offline: Ultralytics letterboxes every image to 640 px (long side) on the fly.
  * Training augmentation = Ultralytics defaults (mosaic, HSV jitter, flip-LR 0.5, scale 0.5,
    translate 0.1), mosaic switched off for the last 2 epochs.

  Fair comparison - common class space (scripts/04_evaluate.py):
  The baseline predicts the 80 COCO classes, the fine-tuned model the 10 VisDrone classes.
  For the head-to-head comparison GT and predictions of BOTH models are mapped to the 6
  categories that exist in both label sets:
      person  <- pedestrian + people   | COCO person
      bicycle <- bicycle               | COCO bicycle
      car     <- car + van             | COCO car
      motor   <- motor                 | COCO motorcycle
      bus     <- bus                   | COCO bus
      truck   <- truck                 | COCO truck
  tricycle / awning-tricycle (no COCO equivalent) are excluded from that comparison. The
  fine-tuned model is additionally evaluated on all 10 native classes
  (results/finetuned_native10.json).

3. MODELS AND TRAINING PARAMETERS
---------------------------------
  Baseline   : yolov8n.pt (COCO-pretrained, Ultralytics), no fine-tuning.
  Fine-tuned : yolov8n.pt fine-tuned on VisDrone train -> weights/best.pt
  Both: same YOLOv8n architecture, same input resolution 640, same test images,
        conf=0.001, NMS IoU=0.7, max_det=1000 for the accuracy metrics.

  Training configuration (configs/train_config.yaml; the full resolved Ultralytics
  argument list is in runs/finetune_yolov8n_visdrone/args.yaml):
      epochs          12   (CPU-only compute budget, about 34 min per epoch, 6.9 h in total)
      batch size      16
      image size      640
      optimizer       AdamW (beta1 0.937), weight decay 5e-4
      learning rate   lr0 = 0.001, cosine decay to lr0*0.01, 1 warm-up epoch
      best.pt         epoch with the highest val fitness (here epoch 12)
      random seed     0  (seed=0, deterministic=True)

4. EXECUTION ENVIRONMENT
------------------------
  OS        Windows 11 Pro (10.0.22631)
  CPU       12th Gen Intel Core i5-1235U (10 cores), 16 GB RAM
  GPU       none - training, evaluation and timing were all done on the CPU
  Python    3.13.2
  Libraries (requirements.txt): ultralytics 8.4.234, torch 2.12.0 (CPU), torchvision 0.27.0,
            OpenCV 5.0.0, numpy 2.2.6, pandas 2.3.0, matplotlib 3.11.0, pycocotools,
            pillow 12.3.0, pyyaml 6.0.2, python-docx (report generation)
  Inference time / FPS are measured on this CPU, batch size 1, 640 px, on the first 300
  test-dev images after 10 warm-up images. A GPU would be much faster; the relative
  comparison is what matters (identical architecture -> near-identical speed).

5. HOW TO REPRODUCE
-------------------
  pip install -r requirements.txt
  python scripts/00_download_dataset.py         # download VisDrone2019-DET train/val/test-dev
  python scripts/01_prepare_dataset.py          # convert to YOLO format, write configs/visdrone.yaml
  python scripts/02_baseline_eval.py            # Task 1: baseline on test-dev
  python scripts/03_train.py                    # Task 2: fine-tune (configs/train_config.yaml)
  python scripts/04_evaluate.py                 # Task 3: evaluate both models on the same test set
  python scripts/04b_false_positive_analysis.py # false positives at a matched count
  python scripts/05_visualize.py                # figures + comparison table
  python scripts/06_realtime_demo.py --source 0 # real-time demo on a webcam
  python scripts/06_realtime_demo.py --source <video file | stream URL | frame folder>
  python scripts/07_build_report.py             # rebuild the report (DOCX)
  (or simply run run_all.ps1). configs/visdrone.yaml holds an absolute path; step 01 rewrites
  it for your machine. Press q in the demo window to stop. All console output of the original run is in results/logs/.

6. REPOSITORY CONTENTS
----------------------
  scripts/                 complete source code (steps 00-07)
  configs/                 dataset YAML + training configuration
  weights/best.pt          fine-tuned model (best validation epoch)
  runs/finetune_.../       Ultralytics training run: args.yaml, results.csv, curves, PR/F1 plots
  results/                 metrics JSON, comparison table, figures, sample detections, logs
  results/figures/detections/   GT | baseline | fine-tuned, same test images side by side
  demo/realtime_demo.mp4   17 s real-time detection recording (FPS shown on screen). Source: drone clip
                           uav0000182_00000_v from VisDrone2019-VID-val, streamed at 20 FPS:
                           06_realtime_demo.py --source <frame folder> --stream-fps 20 --seconds 17.4 --width 960
  report/                  technical report (DOCX + PDF)
