# Reproduces the whole experiment end-to-end (Windows PowerShell). Run from the repo root.
pip install -r requirements.txt
python scripts/00_download_dataset.py
python scripts/01_prepare_dataset.py
python scripts/02_baseline_eval.py
python scripts/03_train.py
python scripts/04_evaluate.py --baseline yolov8n.pt --finetuned weights/best.pt
python scripts/04b_false_positive_analysis.py
python scripts/05_visualize.py
python scripts/06_realtime_demo.py --source 0 --seconds 20
