# -*- coding: utf-8 -*-
"""
(C7) Đo theo NHÓM trên tập test, với ngưỡng recall 100% đã chọn trên val (lấy từ ket_qua.json của evaluate.py):
  - theo hãng của cấu hình công khai (hang_cua) và theo bộ sinh (cisco_ios, huawei_vrp, junos_set...)
  - riêng NetConfigQA LabD (topology chỉ có trong test)
Mỗi nhóm TP: số TP, số TP sót, điểm nhỏ nhất. Mỗi nhóm FP: số FP, % giảm FP.

  python -X utf8 code\\tong_quat_hoa.py --danh-gia runs\\c7_giu_juniper\\danh_gia --test data\\processed\\pub_v2_n12000_c7\\test.jsonl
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
    a = ap.parse_args()
    d = Path(a.danh_gia)
    k = json.loads((d / "ket_qua.json").read_text(encoding="utf-8"))
    thr = [r for r in k["ket_qua"] if r["phuong_phap"].startswith("DL")][0]["recall_val100"]["nguong"]
    diem = {r["id"]: float(r["diem"]) for r in csv.DictReader(open(d / "diem_test_DL.csv", encoding="utf-8-sig"))}
    hang = {"cfg:" + c["path"]: c["hang"] for c in B.load_configs(da_hang=True)}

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


if __name__ == "__main__":
    main()
