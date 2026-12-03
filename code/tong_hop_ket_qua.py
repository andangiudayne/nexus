# -*- coding: utf-8 -*-
"""
Gom kết quả TEST của nhiều thí nghiệm (đọc <run>/<thư mục đánh giá>/ket_qua.json do evaluate.py ghi) thành một bảng markdown.

  python -X utf8 code\\tong_hop_ket_qua.py --ds "A1 mốc=runs\\gd2_ettin-encoder-32m_v2_n12000\\danh_gia" "C4=runs\\c4_hard_negative\\danh_gia"

Mỗi dòng: PR-AUC, TP sót, % giảm FP (ngưỡng recall 100% chọn trên val) của DL; thêm C3 (trung bình xác suất) nếu có.
"""
import argparse
import json
from pathlib import Path


def lay(k, tien_to):
    r = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(tien_to)]
    return r[0]["recall_val100"] if r else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", required=True, help='các mục "tên=đường dẫn thư mục đánh giá"')
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = ["| Thí nghiệm | DL PR-AUC | DL TP sót | DL giảm FP (%) | B2 PR-AUC | B2 TP sót | B2 giảm FP (%) | C3 TP sót | C3 giảm FP (%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for muc in a.ds:
        ten, d = muc.split("=", 1)
        k = json.loads((Path(d) / "ket_qua.json").read_text(encoding="utf-8"))
        dl, b2, c3 = lay(k, "DL"), lay(k, "B2"), lay(k, "C3 DL + B2: trung bình xác suất")
        f = lambda m, key, p=3: (f"{m[key]:.{p}f}" if isinstance(m[key], float) else str(m[key])) if m else "-"  # noqa: E731
        L.append(f"| {ten} | {f(dl, 'PR_AUC')} | {f(dl, 'TP_sot')} | {f(dl, 'giam_FP_%', 1)} | {f(b2, 'PR_AUC')} | {f(b2, 'TP_sot')} | "
                 f"{f(b2, 'giam_FP_%', 1)} | {f(c3, 'TP_sot')} | {f(c3, 'giam_FP_%', 1)} |")
    s = "\n".join(L)
    if a.out:
        Path(a.out).write_text(s, encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
