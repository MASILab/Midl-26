"""Compute the paper's fairness metrics (PQD / DPM / EOM / AUC + per-tone acc)
for try7's DISEASE head, so they're directly comparable to the FairDisCo
fairness blocks. Reuses try7's model loader from ita_probe; runs try7's binary
erythema classifier (sigmoid of out['logit']) over the test split, grouped by
ITA category.

    python eval_fairness_try7.py \
        --ckpt /workspace-2/experiments/hands_pigrec_try7/best_pig.pt \
        --try7_dir /workspace/code/try7 --split test
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import pandas as pd
import torch

from ita_probe import load_try7, _read_uint8
from hands_dataset import build_dataframe
from fairness_metrics import cal_metrics, format_report
from ita_utils import CATEGORIES, NUM_CATEGORIES


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--try7_dir", default="/workspace/code/try7")
    ap.add_argument("--data_root", default="/workspace/dataset/hands_fake_disease")
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_csv", default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda:0")
    model, transform, _ = load_try7(a.ckpt, device, a.try7_dir)

    metadata = a.metadata or os.path.join(a.data_root, "XXXX-34")
    df = build_dataframe(metadata)
    sub = df[df["split"] == a.split].reset_index(drop=True)
    print(f"try7 disease-fairness eval: split={a.split} n={len(sub)} on {device}")

    rows, buf, meta = [], [], []

    def flush():
        if not buf:
            return
        x = torch.stack(buf).to(device).float()
        out = model(x)
        p1 = torch.sigmoid(out["logit"].reshape(-1))         # P(diseased=1)
        pred = (p1 > 0.5).int()
        conf = torch.where(pred == 1, p1, 1.0 - p1)           # prob of predicted class
        for (lb, code), pr, pp in zip(meta, pred.cpu().tolist(), conf.cpu().tolist()):
            rows.append({"label": int(lb), "fitzpatrick": int(code),
                         "prediction": int(pr), "prediction_probability": float(pp)})
        buf.clear(); meta.clear()

    for _, r in sub.iterrows():
        img = _read_uint8(os.path.join(a.data_root, str(r["image"])))
        buf.append(transform(img))
        meta.append((int(r["label"]), int(r["ita_code"])))
        if len(buf) == a.batch_size:
            flush()
    flush()

    res = pd.DataFrame(rows)
    out_csv = a.out_csv or os.path.join(os.path.dirname(a.ckpt), "try7_disease_results.csv")
    res.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(res)} rows)\n")

    m = cal_metrics(res, num_types=NUM_CATEGORIES, is_binary=True)
    print(format_report(m, CATEGORIES))
    # disease prediction rate sanity (did the head actually predict both classes?)
    print(f"\npredicted-diseased rate: {res['prediction'].mean():.3f} "
          f"(true-diseased rate: {res['label'].mean():.3f})")


if __name__ == "__main__":
    main()
