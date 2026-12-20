"""
Step 4b - Is the higher false-positive count of the fine-tuned model a real problem?
Raises the fine-tuned model's confidence threshold until it makes no more false
positives than the baseline does at conf 0.25, then compares true positives.
Uses the detections scored by 04_evaluate.py (conf >= 0.25, IoU 0.5).
"""
import json
import pickle
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
d = pickle.loads((RES / "cache" / "conf_dists.pkl").read_bytes())
m = json.loads((RES / "metrics_common.json").read_text())
n_gt = m["baseline"]["operating_point"]["TP"] + m["baseline"]["operating_point"]["FN"]
tp, fp = np.array(d["finetuned"]["tp"]), np.sort(d["finetuned"]["fp"])[::-1]
budget = len(d["baseline"]["fp"])
thr = float(fp[budget])                      # keep conf > thr -> at most `budget` FPs
k_tp, k_fp = int((tp > thr).sum()), int((fp > thr).sum())
out = {"baseline_conf0.25": {"TP": len(d["baseline"]["tp"]), "FP": budget,
                             "precision": len(d["baseline"]["tp"]) / (len(d["baseline"]["tp"]) + budget),
                             "recall": len(d["baseline"]["tp"]) / n_gt},
       "finetuned_matched_FP": {"conf_threshold": thr, "TP": k_tp, "FP": k_fp,
                                "precision": k_tp / (k_tp + k_fp), "recall": k_tp / n_gt}}
(RES / "false_positive_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
