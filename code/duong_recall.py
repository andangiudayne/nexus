# -*- coding: utf-8 -*-
"""
(N4) Đường recall – giảm FP cho DL, TF-IDF (B2) và DL + TF-IDF (trung bình xác suất, C3).

Ngưỡng chọn trên VAL theo recall mục tiêu (100%, 99%, 95%; và một dải dày để vẽ đường), đo trên TEST:
recall thực tế, TP sót, % giảm FP. Ghi bảng markdown, JSON và một hình PNG nhỏ.

  python -X utf8 code\\duong_recall.py --ckpt runs\\n2_v4_cs2_s2026\\best --bench data\\processed\\pub_v4_cs2_n12000 \\
      --out runs\\n4_duong_recall --hinh docs\\hinh\\duong_recall_giam_fp.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M                                       # noqa: E402
from data import IncidentDataset, make_collate            # noqa: E402
from evaluate import yhard, win_text, load_model          # noqa: E402
from train import predict, load_rows                      # noqa: E402

MUC_TIEU = [1.0, 0.99, 0.95]


def diem_tfidf(tr, va, te):
    """Giống hệt B2 trong evaluate.py."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(vec.fit_transform(win_text(tr)), yhard(tr))
    return lr.predict_proba(vec.transform(win_text(va)))[:, 1], lr.predict_proba(vec.transform(win_text(te)))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True, help="thư mục benchmark có train/val/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hinh", default=None, help="đường dẫn PNG")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B = Path(a.bench)
    tr, va, te = load_rows(str(B / "train.jsonl")), load_rows(str(B / "val.jsonl")), load_rows(str(B / "test.jsonl"))
    yva, yte = yhard(va), yhard(te)

    s2_va, s2_te = diem_tfidf(tr, va, te)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, cfg = load_model(a.ckpt, device)
    collate = make_collate(tok, cfg["k"], cfg["max_len"])
    mk = lambda rows: DataLoader(IncidentDataset(rows, cfg["rule_names"], tok, cfg["k"], cfg["max_len"]), batch_size=16, collate_fn=collate)  # noqa: E731
    s_va, _, _ = predict(model, mk(va), device)
    s_te, _, _ = predict(model, mk(te), device)
    pp = {"DL": (s_va, s_te), "TF-IDF (B2)": (s2_va, s2_te), "DL + TF-IDF": ((s_va + s2_va) / 2, (s_te + s2_te) / 2)}

    kq = {"ckpt": a.ckpt, "bench": a.bench, "so_TP_val": int(yva.sum()), "so_TP_test": int(yte.sum()), "diem": {}, "duong": {}}
    day = np.round(np.arange(0.90, 1.0001, 0.0025), 4)
    for ten, (sv, st) in pp.items():
        kq["diem"][ten] = []
        for tg in MUC_TIEU:
            t = M.thr_for_recall(sv, yva, tg)
            m = M.at_threshold(st, yte, t)
            kq["diem"][ten].append({"recall_muc_tieu_val": tg, "nguong": t, "recall_test": m["recall"], "TP_sot": m["TP_sot"],
                                    "giam_FP_%": m["giam_FP_%"], "FP_con": m["FP_con"]})
        kq["duong"][ten] = []
        for tg in day:
            m = M.at_threshold(st, yte, M.thr_for_recall(sv, yva, float(tg)))
            kq["duong"][ten].append([float(tg), m["recall"], m["giam_FP_%"]])

    L = ["| Phương pháp | Recall mục tiêu (val) | Recall test | TP sót (test) | Giảm FP test (%) |", "|---|---|---|---|---|"]
    for ten, ds in kq["diem"].items():
        for d in ds:
            L.append(f"| {ten} | {d['recall_muc_tieu_val']:.0%} | {d['recall_test']:.4f} | {d['TP_sot']}/{kq['so_TP_test']} | "
                     f"{d['giam_FP_%']:.1f} |")
    L += ["", f"Ngưỡng chọn trên VAL ({kq['so_TP_val']} TP), đo trên TEST ({kq['so_TP_test']} TP, {len(yte) - kq['so_TP_test']} FP)."]
    (out / "BANG.md").write_text("\n".join(L), encoding="utf-8")
    (out / "duong_recall.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

    if a.hinh:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
        mau = {"DL": "#4C72B0", "TF-IDF (B2)": "#DD8452", "DL + TF-IDF": "#55A868"}
        dau = {1.0: "o", 0.99: "s", 0.95: "^"}
        for ten, ds in kq["duong"].items():
            x = [r[1] * 100 for r in ds]
            y = [r[2] for r in ds]
            ax.plot(x, y, "-", color=mau[ten], lw=1.6, label=ten, alpha=0.85)
            for d in kq["diem"][ten]:
                ax.plot(d["recall_test"] * 100, d["giam_FP_%"], dau[d["recall_muc_tieu_val"]], color=mau[ten], ms=7,
                        mec="black", mew=0.6)
        for tg, mk_ in dau.items():
            ax.plot([], [], mk_, color="gray", mec="black", mew=0.6, label=f"ngưỡng val recall {tg:.0%}")
        ax.set_xlabel("Recall trên test (%)")
        ax.set_ylabel("Giảm FP trên test (%)")
        ax.set_title("Đường recall – giảm FP (ngưỡng chọn trên val)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower left")
        fig.tight_layout()
        Path(a.hinh).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.hinh)
        print(f"[i] Ghi hình {a.hinh}")


if __name__ == "__main__":
    main()
