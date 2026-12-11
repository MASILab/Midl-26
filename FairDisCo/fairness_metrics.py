"""FairDisCo fairness metrics (PQD, DPM, EOM, AUC), ported verbatim in spirit
from the authors' multi_evaluate.ipynb `cal_metrics`, with two changes:

  * the number of sensitive groups is configurable (6 ITA categories here,
    not hard-coded), and
  * divide-by-zero is guarded, because a sparse group (e.g. ITA "Dark") can
    have no test samples of a given condition -- the original notebook assumed
    every group/condition cell was populated.

Definitions (g = sensitive group / skin tone, c = condition class):
  acc_per_type[g] = correct_g / n_g
  avg_acc         = total_correct / total
  PQD = min_g acc[g] / max_g acc[g]                              (higher = fairer)
  DPM = mean_c ( min_g demo[g,c] / max_g demo[g,c] ),
        demo[g,c] = (# predicted c in g) / (# predicted in g)    (demographic parity)
  EOM = mean_c ( min_g eo[g,c]   / max_g eo[g,c]   ),
        eo[g,c]   = (# correct c in g) / (# true c in g)         (equal opportunity)
  AUC = ROC-AUC of the positive class (binary only).

Input CSV columns (produced by eval_fairness_hands.py):
  label, fitzpatrick (1..N skin-tone code), prediction, prediction_probability
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc


def _safe_ratio_mean(num_mat, den_mat):
    """For each column, min_g / max_g over groups where den>0; mean over columns
    that have >=2 valid groups. Returns (value, per_column_ratios)."""
    rate = np.full_like(num_mat, np.nan, dtype=float)
    valid = den_mat > 0
    rate[valid] = num_mat[valid] / den_mat[valid]
    col_ratios = []
    for c in range(rate.shape[1]):
        col = rate[:, c]
        col = col[np.isfinite(col)]
        if col.size >= 2 and col.max() > 0:
            col_ratios.append(col.min() / col.max())
    if not col_ratios:
        return float("nan"), []
    return float(np.mean(col_ratios)), col_ratios


def cal_metrics(df: pd.DataFrame, num_types: int, type_indices=None,
                is_binary: bool = True):
    """df must have columns: label, fitzpatrick (1..num_types), prediction,
    prediction_probability. Returns a dict of metrics."""
    conditions = sorted(df["label"].astype(int).unique())
    n_cond = max(conditions) + 1
    labels_array = np.zeros((num_types, n_cond))        # # true samples [g, c]
    correct_array = np.zeros((num_types, n_cond))       # # correct     [g, c]
    predictions_array = np.zeros((num_types, n_cond))   # # predicted   [g, c]
    positive_list = []

    for _, row in df.iterrows():
        pred = int(row["prediction"])
        label = int(row["label"])
        g = int(row["fitzpatrick"]) - 1                 # 1..N -> 0..N-1
        if not (0 <= g < num_types):
            continue
        labels_array[g, label] += 1
        predictions_array[g, pred] += 1
        if pred == label:
            correct_array[g, label] += 1
        if is_binary:
            p = float(row["prediction_probability"])
            positive_list.append((1.0 - p) if pred == 0 else p)

    if type_indices is None:
        type_indices = list(range(num_types))
    correct_array = correct_array[type_indices]
    labels_array = labels_array[type_indices]
    predictions_array = predictions_array[type_indices]

    # ---- accuracy (overall + per skin tone) --------------------------------
    correct_sumc = correct_array.sum(axis=1)
    labels_sumc = labels_array.sum(axis=1)
    present = labels_sumc > 0
    acc_array = np.full(len(labels_sumc), np.nan)
    acc_array[present] = correct_sumc[present] / labels_sumc[present]
    avg_acc = correct_array.sum() / labels_array.sum() if labels_array.sum() else float("nan")

    acc_present = acc_array[np.isfinite(acc_array)]
    PQD = (acc_present.min() / acc_present.max()
           if acc_present.size >= 2 and acc_present.max() > 0 else float("nan"))

    # ---- DPM (demographic parity) ------------------------------------------
    pred_sumc = predictions_array.sum(axis=1, keepdims=True)
    DPM, _ = _safe_ratio_mean(predictions_array, np.broadcast_to(pred_sumc, predictions_array.shape).copy())

    # ---- EOM (equal opportunity) -------------------------------------------
    EOM, _ = _safe_ratio_mean(correct_array, labels_array)

    # ---- AUC (binary) -------------------------------------------------------
    if is_binary and len(set(df["label"])) == 2:
        fpr, tpr, _ = roc_curve(df["label"].astype(int), positive_list, drop_intermediate=True)
        AUC = float(auc(fpr, tpr))
    else:
        AUC = -1.0

    return {
        "acc_avg": float(avg_acc),
        "acc_per_type": acc_array,
        "n_per_type": labels_sumc,
        "PQD": float(PQD),
        "DPM": float(DPM),
        "EOM": float(EOM),
        "AUC": AUC,
    }


def format_report(m, category_names=None):
    lines = [f"avg accuracy : {m['acc_avg']:.4f}",
             f"AUC (binary) : {m['AUC']:.4f}" if m["AUC"] >= 0 else "AUC          : n/a (not binary)",
             "accuracy per skin tone:"]
    for i, (acc, n) in enumerate(zip(m["acc_per_type"], m["n_per_type"])):
        name = category_names[i] if category_names else f"type{i + 1}"
        lines.append(f"   {name:>12}  n={int(n):>5}  acc={acc:.4f}" if np.isfinite(acc)
                     else f"   {name:>12}  n={int(n):>5}  acc=  n/a")
    lines += [f"PQD (min/max acc)        : {m['PQD']:.4f}   (1.0 = perfectly fair)",
              f"DPM (demographic parity) : {m['DPM']:.4f}   (higher = fairer)",
              f"EOM (equal opportunity)  : {m['EOM']:.4f}   (higher = fairer)"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results_csv")
    ap.add_argument("--num_types", type=int, default=6)
    ap.add_argument("--binary", action="store_true", default=True)
    a = ap.parse_args()
    try:
        from ita_utils import CATEGORIES
    except Exception:
        CATEGORIES = None
    df = pd.read_csv(a.results_csv)
    m = cal_metrics(df, a.num_types, is_binary=a.binary)
    print(format_report(m, CATEGORIES))
