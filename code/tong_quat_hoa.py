# -*- coding: utf-8 -*-
"""
(C7) Đo theo NHÓM trên tập test, với ngưỡng recall 100% đã chọn trên val (lấy từ ket_qua.json của evaluate.py):
  - theo hãng của cấu hình công khai (hang_cua) và theo bộ sinh (cisco_ios, huawei_vrp, junos_set...)
  - riêng NetConfigQA LabD (topology chỉ có trong test)
Mỗi nhóm TP: số TP, số TP sót, điểm nhỏ nhất. Mỗi nhóm FP: số FP, % giảm FP.

  python -X utf8 code\\tong_quat_hoa.py --danh-gia runs\\c7_giu_juniper\\danh_gia --test data\\processed\\pub_v2_n12000_c7\\test.jsonl

(N5) Thêm `--them-tfidf <train.jsonl>`: tính lại điểm TF-IDF (B2, giống evaluate.py) trên test và chấm thêm
B2 và DL + TF-IDF (trung bình xác suất, C3) theo từng nhóm. Ngưỡng của B2 và C3 lấy từ ket_qua.json
(evaluate.py --ket-hop), nên không cần nạp lại model. Không có cờ này thì đầu ra giữ như cũ (chỉ DL).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_public_bench as B   # noqa: E402
import common as C               # noqa: E402

SINH_HANG = {"cisco_ios": "cisco_ios", "huawei_vrp": "huawei", "junos_set": "juniper", "linux_snmpd": "linux",
             "bang_ke_thiet_bi": "bang_ke"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--danh-gia", required=True, help="thư mục đầu ra của evaluate.py (diem_test_DL.csv, ket_qua.json)")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--them-tfidf", default=None, metavar="TRAIN_JSONL",
                    help="(N5) tính thêm B2 TF-IDF và DL + TF-IDF theo nhóm; cần ket_qua.json chạy với --ket-hop")
    a = ap.parse_args()
    d = Path(a.danh_gia)
    k = json.loads((d / "ket_qua.json").read_text(encoding="utf-8"))
    thr = [r for r in k["ket_qua"] if r["phuong_phap"].startswith("DL")][0]["recall_val100"]["nguong"]
    diem = {r["id"]: float(r["diem"]) for r in csv.DictReader(open(d / "diem_test_DL.csv", encoding="utf-8-sig"))}
    hang = {"cfg:" + c["path"]: c["hang"] for c in B.load_configs(da_hang=True)}

    if a.them_tfidf:
        return theo_nhom_nhieu_pp(a, k, diem, hang)

    nhom = defaultdict(list)
    for r in C.read_jsonl(a.test):
        g = r["group"].split("|")[0]
        kind = r["meta"]["kind"]
        s, y = diem[r["id"]], int(r["label"])
        if y == 1:
            h = hang.get(g) if kind.startswith("cfg_cong_khai") else SINH_HANG.get(kind, kind)
            nhom[f"TP | hãng={h}"].append((s, y))
            nhom[f"TP | nguồn={'cấu hình công khai' if kind.startswith('cfg_cong_khai') else 'bộ sinh'}"].append((s, y))
            if "/LabD/" in g:
                nhom["TP | NetConfigQA LabD (chỉ có ở test)"].append((s, y))
        else:
            nhom[f"FP | loại={kind}"].append((s, y))
    L = [f"Ngưỡng DL (recall 100% trên val): {thr:.4f}", "",
         "| Nhóm | Số mẫu | TP sót | Điểm nhỏ nhất | Giảm FP (%) |", "|---|---|---|---|---|"]
    for ten in sorted(nhom):
        v = nhom[ten]
        if ten.startswith("TP"):
            L.append(f"| {ten} | {len(v)} | {sum(s < thr for s, _ in v)} | {min(s for s, _ in v):.4f} | |")
        else:
            L.append(f"| {ten} | {len(v)} | | | {100 * sum(s < thr for s, _ in v) / len(v):.1f} |")
    out = Path(a.out or d / "theo_nhom.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def theo_nhom_nhieu_pp(a, k, diem_dl, hang):
    """(N5) Cùng cách chia nhóm như main(), nhưng chấm DL, B2 TF-IDF và DL + TF-IDF (C3)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from evaluate import yhard, win_text
    from train import load_rows
    tr, te = load_rows(a.them_tfidf), load_rows(a.test)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(vec.fit_transform(win_text(tr)), yhard(tr))
    s2 = lr.predict_proba(vec.transform(win_text(te)))[:, 1]

    def nguong(tien_to):
        r = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(tien_to)]
        if not r:
            sys.exit(f"[!] ket_qua.json không có '{tien_to}' (cần evaluate.py --ket-hop)")
        return r[0]["recall_val100"]["nguong"], r[0]["recall_val100"]
    pp = {"DL": nguong("DL"), "TF-IDF (B2)": nguong("B2"), "DL + TF-IDF": nguong("C3 DL + B2: trung bình xác suất")}

    nhom, tong = defaultdict(list), []
    for r, b in zip(te, s2):
        g = r["group"].split("|")[0]
        kind = r["meta"]["kind"]
        d = diem_dl[r["id"]]
        x = (int(r["label"]), {"DL": d, "TF-IDF (B2)": float(b), "DL + TF-IDF": (d + float(b)) / 2})
        tong.append(x)
        if x[0] == 1:
            h = hang.get(g) if kind.startswith("cfg_cong_khai") else SINH_HANG.get(kind, kind)
            nhom[f"TP | hãng={h}"].append(x)
            if "/LabD/" in g:
                nhom["TP | NetConfigQA LabD (chỉ có ở test)"].append(x)
        else:
            nhom[f"FP | loại={kind}"].append(x)
    so_fp = sum(1 for y, _ in tong if y == 0)
    kiem = [f"{t}: TP sót {sum(1 for y, s in tong if y == 1 and s[t] < v[0])} (ket_qua.json {v[1]['TP_sot']}), "
            f"giảm FP {100 * sum(1 for y, s in tong if y == 0 and s[t] < v[0]) / so_fp:.1f}% (ket_qua.json {v[1]['giam_FP_%']:.1f}%)"
            for t, v in pp.items()]
    L = ["Ngưỡng recall 100% chọn trên val (từ ket_qua.json): " + ", ".join(f"{t} {v[0]:.4f}" for t, v in pp.items()), "",
         "Kiểm tra: tổng trên test tính lại so với ket_qua.json — " + "; ".join(kiem), "",
         "| Nhóm | Số mẫu | " + " | ".join(pp) + " |", "|---|---|" + "---|" * len(pp)]
    for ten in sorted(nhom):
        v = nhom[ten]
        o = []
        for t, (thr, _) in pp.items():
            if ten.startswith("TP"):
                o.append(f"sót {sum(s[t] < thr for _, s in v)} (min {min(s[t] for _, s in v):.4f})")
            else:
                o.append(f"giảm FP {100 * sum(s[t] < thr for _, s in v) / len(v):.1f}%")
        L.append(f"| {ten} | {len(v)} | " + " | ".join(o) + " |")
    out = Path(a.out or Path(a.danh_gia) / "theo_nhom_nhieu_pp.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
