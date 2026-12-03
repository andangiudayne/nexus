# -*- coding: utf-8 -*-
"""
Đánh giá model DL trên tập test + so với baseline, cùng ngưỡng chọn trên VAL (không chọn lại trên test).

  D:\\anaconda\\python.exe -X utf8 code\\evaluate.py --ckpt runs\\stage2_pub\\best --train data\\processed\\pub\\train.jsonl --val data\\processed\\pub\\val.jsonl --test data\\processed\\pub\\test.jsonl --out runs\\stage2_pub\\danh_gia

Baseline:
  B0  DLP mặc định: mọi regex 1 điểm, ngưỡng 1 -> mọi incident đều báo (recall 100%, giảm FP 0%)
  B1  Hồi quy logistic trên vector luật (class_weight=balanced)
  B2  TF-IDF ký tự (3-5 gram) trên các cửa sổ + hồi quy logistic — "ML cổ điển" đọc nội dung
  DL  HybridMIL (deep learning)
Ngưỡng mỗi phương pháp = ngưỡng cao nhất giữ 100% TP trên VAL (và bản 99%); báo cáo trên TEST kèm CI95 bootstrap.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                   # noqa: E402
import metrics as M                                  # noqa: E402
from data import IncidentDataset, make_collate       # noqa: E402
from model import HybridMIL                          # noqa: E402
from train import predict, load_rows                 # noqa: E402


def yhard(rows):
    return np.array([int((r.get("label") if r.get("label") is not None else (r.get("label_soft") or 0) >= 0.5)) for r in rows])


def rule_X(rows, names):
    return np.array([[float((r.get("rules") or {}).get(n, 0)) for n in names] for r in rows])


def win_text(rows):
    return [" \n ".join(w["window"] for w in (r.get("windows") or [])) or (r.get("text") or "")[:600] for r in rows]


def report(name, s_val, y_val, s_te, y_te, prev, boot):
    res = {}
    for tgt in (1.0, 0.99):
        t = M.thr_for_recall(s_val, y_val, tgt)
        res[f"recall_val{int(tgt * 100)}"] = M.summary(s_te, y_te, t, prev, boot if tgt == 1.0 else 0)
    return {"phuong_phap": name, **res}


def load_model(ckpt, device):
    from transformers import AutoTokenizer
    cfg = json.loads((Path(ckpt) / "config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = HybridMIL(cfg["encoder"], cfg["rule_names"], use_rules=cfg["use_rules"], use_host=cfg["use_host"], pooling=cfg["pooling"])
    model.load_state_dict(torch.load(Path(ckpt) / "model.pt", map_location=device))
    return model.to(device).eval(), tok, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prevalence", type=float, default=0.10, help="tỉ lệ TP GIẢ ĐỊNH để quy đổi precision (minh hoạ)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--exclude-holdout-train", action="store_true")
    ap.add_argument("--ket-hop", action="store_true", help="(C3) thêm phương pháp kết hợp DL + B2 (trung bình xác suất / trung bình hạng)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr = load_rows(a.train, a.exclude_holdout_train)
    va, te = load_rows(a.val), load_rows(a.test)
    ytr, yva, yte = yhard(tr), yhard(va), yhard(te)
    print(f"[i] train {len(tr)} (TP {ytr.sum()}) | val {len(va)} (TP {yva.sum()}) | test {len(te)} (TP {yte.sum()})")
    results = []

    # B0
    results.append(report("B0 DLP mặc định (mọi incident đều báo)", np.ones(len(va)), yva, np.ones(len(te)), yte, a.prevalence, 0))

    # B1
    from sklearn.linear_model import LogisticRegression
    names = C.rule_names(C.load_rules())
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(rule_X(tr, names), ytr)
    results.append(report("B1 Hồi quy logistic trên vector luật", lr.predict_proba(rule_X(va, names))[:, 1], yva,
                          lr.predict_proba(rule_X(te, names))[:, 1], yte, a.prevalence, a.boot))

    # B2
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
    Xtr = vec.fit_transform(win_text(tr))
    lr2 = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(Xtr, ytr)
    s2_va, s2_te = lr2.predict_proba(vec.transform(win_text(va)))[:, 1], lr2.predict_proba(vec.transform(win_text(te)))[:, 1]
    results.append(report("B2 TF-IDF ký tự + hồi quy logistic (ML cổ điển)", s2_va, yva, s2_te, yte, a.prevalence, a.boot))

    # DL
    model, tok, cfg = load_model(a.ckpt, device)
    collate = make_collate(tok, cfg["k"], cfg["max_len"])
    mk = lambda rows: DataLoader(IncidentDataset(rows, cfg["rule_names"], tok, cfg["k"], cfg["max_len"]), batch_size=16, collate_fn=collate)  # noqa: E731
    s_va, _, _ = predict(model, mk(va), device)
    s_te, _, ids_te = predict(model, mk(te), device)
    results.append(report(f"DL HybridMIL ({Path(cfg['encoder']).name})", s_va, yva, s_te, yte, a.prevalence, a.boot))

    if a.ket_hop:   # (C3) kết hợp DL với B2, không học thêm tham số nào trên val (val chỉ dùng chọn ngưỡng)
        results.append(report("C3 DL + B2: trung bình xác suất", (s_va + s2_va) / 2, yva, (s_te + s2_te) / 2, yte,
                              a.prevalence, a.boot))

        def hang(ref, x):   # hạng theo phân phối điểm trên VAL của chính phương pháp đó (ECDF), đưa hai thang điểm về [0,1]
            ref = np.sort(ref)
            return np.searchsorted(ref, x, side="right") / len(ref)
        results.append(report("C3 DL + B2: trung bình hạng (ECDF trên val)",
                              (hang(s_va, s_va) + hang(s2_va, s2_va)) / 2, yva,
                              (hang(s_va, s_te) + hang(s2_va, s2_te)) / 2, yte, a.prevalence, a.boot))

    # TP bị sót trên test (để người xem lại)
    t100 = M.thr_for_recall(s_va, yva, 1.0)
    sot = [{"id": i, "diem": float(s), "nguon": r.get("source"), "loai": (r.get("meta") or {}).get("kind")}
           for i, s, y, r in zip(ids_te, s_te, yte, te) if y == 1 and s < t100]
    (out / "ket_qua.json").write_text(json.dumps({"ket_qua": results, "tp_bi_sot_DL": sot}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "diem_test_DL.csv", "w", encoding="utf-8-sig") as f:
        f.write("id,diem,nhan\n")
        for i, s, y in zip(ids_te, s_te, yte):
            f.write(f"{i},{s:.6f},{y}\n")

    # bảng tóm tắt markdown
    L = ["| Phương pháp | PR-AUC | ROC-AUC | Recall test | TP sót | Giảm FP (%) | CI95 giảm FP | Giảm alert (%) | Precision @prev |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        m = r["recall_val100"]
        ci = m.get("giam_FP_CI95", ["", ""])
        pk = [k for k in m if k.startswith("precision@prev")]
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) and v == v else str(v)  # noqa: E731
        L.append(f"| {r['phuong_phap']} | {fmt(m['PR_AUC'])} | {fmt(m['ROC_AUC'])} | {fmt(m['recall'])} | {m['TP_sot']} | "
                 f"{m['giam_FP_%']:.1f} | {('%.1f–%.1f' % tuple(ci)) if ci and ci[0] != '' and ci[0] == ci[0] else '-'} | "
                 f"{m['giam_alert_%']:.1f} | {fmt(m[pk[0]]) if pk else '-'} |")
    L += ["", "Ngưỡng của mỗi phương pháp = ngưỡng cao nhất giữ 100% TP trên VAL; số trên là kết quả TEST.",
          f"Precision quy đổi về tỉ lệ TP giả định {a.prevalence:.1%}."]
    if sot:
        L += ["", f"**DL sót {len(sot)} TP trên test** (xem `ket_qua.json` -> tp_bi_sot_DL)."]
    (out / "BANG_KET_QUA.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
