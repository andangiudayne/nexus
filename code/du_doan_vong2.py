# -*- coding: utf-8 -*-
"""
(V3) Dự đoán đăng ký trước cho tập giữ kín vòng 2 (chia7–9), viết TRƯỚC khi huấn luyện bất kỳ run nào trên chia7–9.

Chỉ dùng: số TP val/test của chia7–9 (dòng thống kê số lượng trong log dựng runs/v2_log/build_*.log, ngoại lệ cho phép),
kết quả V1 (runs/v1_conformal/ket_qua.json: tỉ lệ đo/công thức và hoán vị nhóm/công thức trên 7 tập chọn) và bảng chọn V2
(runs/v2_chon_*/ket_qua.json: giảm FP của phương pháp được chọn trên 7 tập chọn). Không đọc test.jsonl.

  .venv\\Scripts\\python.exe -X utf8 code\\du_doan_vong2.py --out runs\\v3_du_doan
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformal import PP, ek, p0, pmf_kk   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def dem_tp(nhan, k):
    """Chỉ đọc dòng {"so_luong": ..., "tp": ...} của log dựng."""
    for x in (ROOT / "runs" / "v2_log" / f"build_{nhan}_chia{k}.log").read_text(encoding="utf-8").splitlines():
        m = re.match(r'^\{"so_luong".*\}$', x.strip())
        if m:
            d = json.loads(x)
            return d["tp"]["val"], d["tp"]["test"]
    raise RuntimeError("không thấy dòng thống kê")


def khoang(pmfs, q=(0.05, 0.95)):
    d = np.array([1.0])
    for p in pmfs:
        d = np.convolve(d, p)
    c = np.cumsum(d)
    return [int(np.searchsorted(c, x)) for x in q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v1 = json.loads((ROOT / "runs" / "v1_conformal" / "ket_qua.json").read_text(encoding="utf-8"))
    kq = {}
    L = ["# V3: dự đoán đăng ký trước cho chia7–9", ""]
    for nhan in ("v4", "v5"):
        chon = json.loads((ROOT / "runs" / f"v2_chon_{nhan}" / "ket_qua.json").read_text(encoding="utf-8"))
        rows = [r for r in v1["tap"][nhan] if r["vai"] == "chon"]
        ti_do = {p: sum(r["K_do_TB"] for r in rows if r["pp"] == p) / sum(r["EK_cong_thuc"] for r in rows if r["pp"] == p) for p in PP}
        ti_b = {p: sum(r["EK_hv_b"] for r in rows if r["pp"] == p) / sum(r["EK_cong_thuc"] for r in rows if r["pp"] == p) for p in PP}
        tap = []
        for k in (7, 8, 9):
            n, m = dem_tp(nhan, k)
            tap.append({"tap": f"chia{k}", "n": n, "m": m, "EK": ek(n, m), "P0": p0(n, m),
                        "P_K_ge2": 1 - float(pmf_kk(n, m, 0)[:2].sum()), "khoang90": khoang([pmf_kk(n, m, 0)])})
        tong = {"n": sum(t["n"] for t in tap), "m": sum(t["m"] for t in tap), "EK": sum(t["EK"] for t in tap),
                "P0_ca_3": float(np.prod([t["P0"] for t in tap])), "khoang90": khoang([pmf_kk(t["n"], t["m"], 0) for t in tap]),
                "so_tap_0_ky_vong": sum(t["P0"] for t in tap)}
        dd = chon["duoc_chon"]
        f = [chon["bang"][t][dd]["giam_FP_TB"] for t in chon["tap"]]
        ftf = [chon["bang"][t]["TFIDF"]["giam_FP_TB"] for t in chon["tap"]]
        S7 = {p: chon["tong"][p]["S"] for p in chon["tong"]}
        kq[nhan] = {"tap": tap, "tong": tong, "ti_le_do_V1": ti_do, "ti_le_hv_nhom_V1": ti_b, "duoc_chon": dd,
                    "giam_FP_du_doan": {"TB": float(np.mean(f)), "min": float(min(f)), "max": float(max(f))},
                    "giam_FP_TFIDF_tham_khao": {"TB": float(np.mean(ftf)), "min": float(min(ftf)), "max": float(max(ftf))},
                    "S_7_tap": S7}
        L += [f"## Nhãn {nhan}", "", "| Tập | n (TP val) | m (TP test) | E[K] = m/(n+1) | P(K=0) = n/(n+m) | P(K≥2) | khoảng 90% của K |",
              "|---|---|---|---|---|---|---|"]
        for t in tap:
            L.append(f"| {t['tap']} | {t['n']} | {t['m']} | {t['EK']:.2f} | {t['P0']:.3f} | {t['P_K_ge2']:.3f} | {t['khoang90'][0]}–{t['khoang90'][1]} |")
        L.append(f"| **tổng 3 tập** | {tong['n']} | {tong['m']} | **{tong['EK']:.2f}** | P(0 sót cả 3) ≈ **{tong['P0_ca_3']:.3f}**; "
                 f"số tập 0 sót kỳ vọng {tong['so_tap_0_ky_vong']:.2f} | | ΣK: {tong['khoang90'][0]}–{tong['khoang90'][1]} |")
        L += ["", "Dự đoán ΣK (tổng TP sót trên 3 tập) cho mỗi phương pháp ngưỡng \"TP val thấp nhất\" "
              "(DL, DL+TFIDF: TB 3 seed). (1) công thức; (2) hoán vị theo nhóm = công thức × tỉ lệ (b)/công thức đo ở V1; "
              "(3) thực nghiệm = công thức × tỉ lệ đo/công thức ở V1 (7 tập chọn).", "",
              "| Phương pháp | (1) công thức | (2) hoán vị nhóm | (3) thực nghiệm V1 | tỉ lệ V1 đo/công thức | kỳ vọng |", "|---|---|---|---|---|---|"]
        for p in PP:
            ky = "khớp công thức" if p == "TFIDF" else "vượt công thức (chọn checkpoint trên val, tương quan cụm)"
            L.append(f"| {p} | {tong['EK']:.2f} | {tong['EK'] * ti_b[p]:.2f} | {tong['EK'] * ti_do[p]:.2f} | {ti_do[p]:.2f} | {ky} |")
        L += ["", f"Phương pháp được chọn: **{dd}**. Giảm FP dự đoán (TB và min–max trên 7 tập chọn): "
              f"**{np.mean(f):.1f}% ({min(f):.1f}–{max(f):.1f}%)**; TF-IDF tham khảo {np.mean(ftf):.1f}% ({min(ftf):.1f}–{max(ftf):.1f}%).", ""]
    (Path(a.out)).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path(a.out) / "DU_DOAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
