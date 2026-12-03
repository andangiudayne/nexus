# -*- coding: utf-8 -*-
"""
(C4) Hard-negative mining.

1. Dựng một KHO FP mới bằng build_public_bench.py với seed khác và --pos 0 (chỉ FP); chỉ dùng phần train.jsonl của kho
   (nguồn thuộc split train, không đụng nguồn của val/test).
2. Dùng model của lần chạy trước chấm điểm kho; lấy --top FP có điểm CAO nhất (FP "khó" với model hiện tại).
3. Ghi train mới = train cũ + các FP khó đó (nhãn FP do bộ sinh gán, giống mọi FP khác của benchmark).

  python -I -X utf8 code\\build_public_bench.py --n 40000 --pos 0 --nhan-v2 --seed 777 --out data\\processed\\kho_fp_c4
  python -X utf8 code\\hard_negative.py --ckpt runs\\gd2_ettin-encoder-32m_v2_n12000\\best --kho data\\processed\\kho_fp_c4\\train.jsonl ^
         --train data\\processed\\pub_v2_n12000\\train.jsonl --top 2000 --out data\\processed\\pub_v2_n12000_c4\\train.jsonl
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
import common as C                                   # noqa: E402
from data import IncidentDataset, make_collate       # noqa: E402
from evaluate import load_model                      # noqa: E402
from train import predict                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kho", required=True, help="jsonl kho FP (chỉ phần train)")
    ap.add_argument("--train", required=True, help="train.jsonl gốc")
    ap.add_argument("--top", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, cfg = load_model(a.ckpt, device)
    kho = [r for r in C.read_jsonl(a.kho) if r.get("label") == 0]
    for i, r in enumerate(kho):
        r["id"] = f"c4-{i:06d}"
    ds = IncidentDataset([{**r, "text": (r.get("text") or "")[:600]} for r in kho], cfg["rule_names"], tok, cfg["k"], cfg["max_len"])
    s, _, _ = predict(model, DataLoader(ds, batch_size=32, collate_fn=make_collate(tok, cfg["k"], cfg["max_len"])), device)
    order = np.argsort(-s)[: a.top]
    chon = [kho[i] for i in order]
    for i in order:
        kho[i]["meta"]["c4_diem"] = float(s[i])
    goc = list(C.read_jsonl(a.train))
    C.write_jsonl(a.out, goc + chon)
    thr = cfg.get("nguong_recall100_val")
    tk = {"kho_FP": len(kho), "chon": len(chon), "diem_nho_nhat_duoc_chon": float(s[order[-1]]),
          "kho_vuot_nguong_val": int((s >= thr).sum()) if thr is not None else None, "nguong_val": thr,
          "loai_FP_kho": dict(Counter(kho[i]["meta"]["kind"] for i in order).most_common()),
          "loai_FP_toan_kho": dict(Counter(r["meta"]["kind"] for r in kho).most_common())}
    Path(a.out).with_name("hard_negative.json").write_text(json.dumps(tk, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(tk, ensure_ascii=False))
    print(f"[i] train mới: {len(goc)} + {len(chon)} FP khó -> {a.out}")


if __name__ == "__main__":
    main()
