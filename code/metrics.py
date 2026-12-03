# -*- coding: utf-8 -*-
"""Đo lường theo đúng tiêu chí dự án: KHÔNG SÓT TP là ưu tiên 1, sau đó mới tới giảm FP.

- thr_for_recall: ngưỡng cao nhất vẫn giữ được >= target recall (target 1.0 = điểm TP thấp nhất trên tập hiệu chỉnh)
- at_threshold: số alert, TP/FP giữ lại, recall, precision, % giảm FP, % giảm alert
- precision ở tỉ lệ TP thực tế (prevalence) để không bị "đẹp" do tập test cân bằng hơn thực tế
- bootstrap: khoảng tin cậy 95%
"""
import math

import numpy as np


def thr_for_recall(scores, y, target=1.0, margin=1e-6):
    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    pos = np.sort(s[y == 1])
    if len(pos) == 0:
        return float("nan")
    k = int(math.floor((1.0 - target) * len(pos) + 1e-9))   # số TP được phép sót
    return float(pos[min(k, len(pos) - 1)] - margin)


def at_threshold(scores, y, t, prevalence=None):
    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    alert = s >= t
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    P, N = int((y == 1).sum()), int((y == 0).sum())
    rec = tp / P if P else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    fpr = fp / N if N else float("nan")
    out = {"nguong": float(t), "n": int(len(y)), "so_TP": P, "so_FP": N, "alert": int(alert.sum()),
           "TP_giu": tp, "TP_sot": P - tp, "FP_con": fp, "recall": rec, "precision": prec,
           "giam_FP_%": 100 * (1 - fp / N) if N else float("nan"),
           "giam_alert_%": 100 * (1 - alert.sum() / len(y)) if len(y) else float("nan")}
    if prevalence and rec == rec and fpr == fpr:
        den = rec * prevalence + fpr * (1 - prevalence)
        out[f"precision@prev{prevalence:g}"] = rec * prevalence / den if den else float("nan")
    return out


def ranking(scores, y):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int)
    if len(set(y.tolist())) < 2:
        return {"PR_AUC": float("nan"), "ROC_AUC": float("nan")}
    return {"PR_AUC": float(average_precision_score(y, scores)), "ROC_AUC": float(roc_auc_score(y, scores))}


def bootstrap(scores, y, t, n=1000, seed=0):
    """CI 95% cho recall, % giảm FP, PR-AUC tại ngưỡng cố định t (ngưỡng đã chọn trên val, không chọn lại)."""
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, float)
    y = np.asarray(y).astype(int)
    R, F, A = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0 or (1 - y[i]).sum() == 0:
            continue
        m = at_threshold(s[i], y[i], t)
        R.append(m["recall"])
        F.append(m["giam_FP_%"])
        A.append(ranking(s[i], y[i])["PR_AUC"])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2
    return {"recall_CI95": ci(R), "giam_FP_CI95": ci(F), "PR_AUC_CI95": ci(A), "so_lan": len(R)}


def summary(scores, y, t, prevalence=None, boot=0):
    out = {**ranking(scores, y), **at_threshold(scores, y, t, prevalence)}
    if boot:
        out.update(bootstrap(scores, y, t, n=boot))
    return out
