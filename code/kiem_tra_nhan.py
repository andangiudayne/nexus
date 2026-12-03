# -*- coding: utf-8 -*-
"""
(C5) Kiểm tra nhãn theo kiểu confident learning (Northcutt và cộng sự, 2021) cho bài toán 2 lớp.

Điểm "ngoài mẫu" cho từng incident:
  - train: TF-IDF + hồi quy logistic (như B2) chấm bằng kiểm định chéo 5 phần (mỗi mẫu được chấm bởi model không thấy nó)
  - val  : model DL (--ckpt) — model không học trên val
Ngưỡng tự tin mỗi lớp: t1 = điểm TB của các mẫu nhãn TP; t0 = (1 - điểm) TB của các mẫu nhãn FP.
  - TP đáng ngờ: nhãn TP nhưng (1 - p) >= t0  (trông giống FP một cách tự tin)
  - FP đáng ngờ: nhãn FP nhưng p >= t1       (trông giống TP một cách tự tin)
Đầu ra (<out>/): nghi_van.md (bảng theo loại nội dung + từng mẫu, kèm đoạn cửa sổ đầu để xem bằng mắt), nghi_van.json.

  python -X utf8 code\\kiem_tra_nhan.py --ckpt runs\\gd2_ettin-encoder-32m_v2_n12000\\best --bench data\\processed\\pub_v2_n12000 --out runs\\c5_kiem_tra_nhan
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import IncidentDataset, make_collate       # noqa: E402
from evaluate import load_model, win_text, yhard     # noqa: E402
from train import load_rows, predict                 # noqa: E402


def nghi_van(rows, p, nguon):
    y = yhard(rows)
    t1 = float(p[y == 1].mean())
    t0 = float((1 - p[y == 0]).mean())
    out = []
    for r, s, l in zip(rows, p, y):
        if (l == 1 and 1 - s >= t0) or (l == 0 and s >= t1):
            w = (r.get("windows") or [{}])[0]
            out.append({"id": r["id"], "nhan": int(l), "diem": float(s), "nguon_diem": nguon,
                        "loai": (r.get("meta") or {}).get("kind"), "carrier": (r.get("meta") or {}).get("carrier"),
                        "nhieu_kem": (r.get("meta") or {}).get("nhieu_kem"),
                        "luat": [k for k, v in (r.get("rules") or {}).items() if v and k.startswith("G")],
                        "cua_so_dau": (w.get("rule", ""), (w.get("window") or "")[:400])})
    return out, {"t1": t1, "t0": t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_rows(Path(a.bench) / "train.jsonl"), load_rows(Path(a.bench) / "val.jsonl")

    # train: B2 kiểm định chéo (chia theo group để mẫu cùng nguồn không vừa train vừa chấm)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    ytr = yhard(tr)
    X = win_text(tr)
    p_tr = np.zeros(len(tr))
    groups = [r.get("group", r["id"]).split("|")[0] for r in tr]
    for f, (i_fit, i_te) in enumerate(GroupKFold(n_splits=a.folds).split(X, ytr, groups)):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
        lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(vec.fit_transform([X[i] for i in i_fit]), ytr[i_fit])
        p_tr[i_te] = lr.predict_proba(vec.transform([X[i] for i in i_te]))[:, 1]
        print(f"[i] fold {f + 1}/{a.folds} xong")

    # val: DL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, cfg = load_model(a.ckpt, device)
    dl = DataLoader(IncidentDataset(va, cfg["rule_names"], tok, cfg["k"], cfg["max_len"]), batch_size=32,
                    collate_fn=make_collate(tok, cfg["k"], cfg["max_len"]))
    p_va, _, _ = predict(model, dl, device)

    nv_tr, t_tr = nghi_van(tr, p_tr, "B2_cv5_train")
    nv_va, t_va = nghi_van(va, p_va, "DL_val")
    tat_ca = nv_tr + nv_va
    tong = Counter((r["meta"]["kind"], int(r["label"])) for r in tr + va)
    dem = Counter((x["loai"], x["nhan"]) for x in tat_ca)
    L = ["# Nhãn đáng ngờ (confident learning)", "",
         f"Ngưỡng tự tin: train (B2, CV {a.folds} phần) t1={t_tr['t1']:.3f}, t0={t_tr['t0']:.3f}; val (DL) t1={t_va['t1']:.3f}, t0={t_va['t0']:.3f}.", "",
         "| Loại nội dung | Nhãn | Số mẫu (train+val) | Số đáng ngờ | Tỉ lệ |", "|---|---|---|---|---|"]
    for (k, l), n in sorted(dem.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {'TP' if l else 'FP'} | {tong[(k, l)]} | {n} | {100 * n / max(1, tong[(k, l)]):.1f}% |")
    L += ["", "## Từng mẫu (TP đáng ngờ trước, điểm tăng dần; rồi FP đáng ngờ, điểm giảm dần)", ""]
    for x in sorted([x for x in tat_ca if x["nhan"] == 1], key=lambda x: x["diem"]) + \
            sorted([x for x in tat_ca if x["nhan"] == 0], key=lambda x: -x["diem"]):
        L.append(f"- `{x['id']}` nhãn {'TP' if x['nhan'] else 'FP'}, điểm {x['diem']:.3f} ({x['nguon_diem']}), loại `{x['loai']}`, "
                 f"carrier {x['carrier']}, nhiễu kèm {x['nhieu_kem']}, luật {x['luat']}")
        L.append("  ```\n  [" + x["cua_so_dau"][0] + "] " + x["cua_so_dau"][1].replace("```", "ˋˋˋ").replace("\n", "\n  ") + "\n  ```")
    (out / "nghi_van.md").write_text("\n".join(L), encoding="utf-8")
    (out / "nghi_van.json").write_text(json.dumps({"nguong": {"train": t_tr, "val": t_va}, "mau": tat_ca}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("\n".join(L[:6 + len(dem)]))
    print(f"[i] {len(nv_tr)} mẫu train + {len(nv_va)} mẫu val đáng ngờ -> {out / 'nghi_van.md'}")


if __name__ == "__main__":
    main()
