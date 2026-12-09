# -*- coding: utf-8 -*-
"""
(V4) So sánh dự đoán đăng ký trước (V3, runs/v3_du_doan/ket_qua.json; docs/quy_trinh_vong2.md mục 6) với kết quả đo
trên chia7–9 (ket_hop_nang_cao.py tinh → runs/v4_bang_<nhãn>/ket_qua.json), theo đúng tiêu chí mục 6.4.

  .venv\\Scripts\\python.exe -X utf8 code\\so_sanh_du_doan.py --out runs\\v4_so_sanh
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PP = ["TFIDF", "DL", "DL+TFIDF", "DL_ens", "DL_ens+TFIDF"]
DL4 = ["DL", "DL+TFIDF", "DL_ens", "DL_ens+TFIDF"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tien-to", default="v4_bang", help="thư mục bảng đo: runs/<tiền tố>_<nhãn> (đổi chỉ để thử script)")
    a = ap.parse_args()
    dd = json.loads((ROOT / "runs" / "v3_du_doan" / "ket_qua.json").read_text(encoding="utf-8"))
    L = ["# V4: dự đoán đăng ký trước (V3) so với đo được trên chia7–9", ""]
    kq = {}
    for nhan in ("v4", "v5"):
        do_ = json.loads((ROOT / "runs" / f"{a.tien_to}_{nhan}" / "ket_qua.json").read_text(encoding="utf-8"))
        d = dd[nhan]
        tens = [t["tap"] for t in d["tap"]]
        E = d["tong"]["EK"]
        lo, hi = d["tong"]["khoang90"]
        chon = d["duoc_chon"]
        L += [f"## Nhãn {nhan} (phương pháp được chọn: {chon})", "",
              "| Phương pháp | " + " | ".join(f"{t}: E[K] / đo" for t in tens) +
              " | **ΣK đo** (TB seed) | (1) công thức | (2) hoán vị nhóm | (3) thực nghiệm V1 | trong khoảng 90% (0–" + f"{hi})" +
              " | số tập 0 sót: đo / kỳ vọng |", "|---" * (len(tens) + 7) + "|"]
        r_nhan = {}
        for p in PP + ([chon] if chon not in PP else []):
            b = [do_["bang"][t]["pp"][p] for t in tens]
            sk = sum(x["TP_sot_TB"] for x in b)
            z = sum(sum(v == 0 for v in x["TP_sot"]) / len(x["TP_sot"]) for x in b)
            o = [f"{t['EK']:.2f} / {'/'.join(map(str, x['TP_sot']))}" for t, x in zip(d["tap"], b)]
            if p in PP:
                c1, c2, c3 = E, E * d["ti_le_hv_nhom_V1"][p], E * d["ti_le_do_V1"][p]
                L.append(f"| {p} | " + " | ".join(o) + f" | **{sk:.2f}** | {c1:.2f} | {c2:.2f} | {c3:.2f} | "
                         f"{'có' if sk <= hi + 1e-9 else '**không**'} | {z:.2f} / {d['tong']['so_tap_0_ky_vong']:.2f} |")
            else:
                L.append(f"| {p} (lề; công thức không áp dụng) | " + " | ".join(f"— / {'/'.join(map(str, x['TP_sot']))}" for x in b)
                         + f" | **{sk:.2f}** | — | — | dự đoán 1,4–2,1; ≤ DL_ens | — | {z:.2f} / — |")
            r_nhan[p] = {"tong_K": sk, "so_tap_0": z, "TP_sot": [x["TP_sot"] for x in b],
                         "giam_FP": [x["giam_FP_TB"] for x in b]}
        # tiêu chí mục 6.4
        tc = {}
        tc["1_TFIDF_trong_khoang"] = r_nhan["TFIDF"]["tong_K"] <= hi + 1e-9
        vuot = [p for p in DL4 if r_nhan[p]["tong_K"] > E]
        tc["2_DL_vuot"] = "có (cả 4)" if len(vuot) == 4 else (f"một phần ({len(vuot)}/4: {', '.join(vuot)})" if vuot else "không (0/4)")
        tc["3_moi_pp_trong_khoang"] = {p: r_nhan[p]["tong_K"] <= hi + 1e-9 for p in PP}
        tc["4_so_tap_0"] = {p: r_nhan[p]["so_tap_0"] for p in PP}
        f = r_nhan[chon]["giam_FP"]
        fb = sum(f) / len(f)
        g = d["giam_FP_du_doan"]
        tc["5_giam_FP_chon"] = {"do_TB": fb, "theo_tap": f, "du_doan_TB": g["TB"], "khoang": [g["min"], g["max"]],
                                "dung": g["min"] - 1e-9 <= fb <= g["max"] + 1e-9}
        ftf = r_nhan["TFIDF"]["giam_FP"]
        if chon not in PP:
            tc["le_khong_qua_DL_ens"] = all(sum(x) <= sum(y) for x, y in zip(r_nhan[chon]["TP_sot"], r_nhan["DL_ens"]["TP_sot"]))
        L += ["", "**Tiêu chí mục 6.4 của quy trình:**",
              f"1. TF-IDF khớp lý thuyết (ΣK trong 0–{hi}): **{'có' if tc['1_TFIDF_trong_khoang'] else 'không'}** "
              f"(ΣK = {r_nhan['TFIDF']['tong_K']:.0f}, E = {E:.2f}).",
              f"2. DL vượt E[K] công thức ({E:.2f}): **{tc['2_DL_vuot']}** (" +
              ", ".join(f"{p} {r_nhan[p]['tong_K']:.2f}" for p in DL4) + ").",
              "3. Mọi phương pháp ngưỡng \"TP val thấp nhất\" có ΣK trong khoảng 90%: " +
              ", ".join(f"{p} {'có' if v else '**không**'}" for p, v in tc["3_moi_pp_trong_khoang"].items()) + ".",
              f"4. Số tập 0 sót (kỳ vọng {d['tong']['so_tap_0_ky_vong']:.2f}/3): " +
              ", ".join(f"{p} {v:.2f}" for p, v in tc["4_so_tap_0"].items()) + ".",
              f"5. Giảm FP của {chon}: đo **{fb:.1f}%** (" + " / ".join(f"{x:.1f}" for x in f) +
              f"), dự đoán {g['TB']:.1f}% ({g['min']:.1f}–{g['max']:.1f}%): **{'đúng' if tc['5_giam_FP_chon']['dung'] else 'không đúng'}**. "
              f"TF-IDF đo {sum(ftf) / len(ftf):.1f}% (dự đoán tham khảo {d['giam_FP_TFIDF_tham_khao']['TB']:.1f}%)."]
        if chon not in PP:
            L.append(f"6. {chon} sót không nhiều hơn DL_ens ở từng tập: **{'có' if tc['le_khong_qua_DL_ens'] else 'không'}**; "
                     f"ΣK = {r_nhan[chon]['tong_K']:.0f} so với dự đoán 1,4–2,1.")
        L.append("")
        kq[nhan] = {"do": r_nhan, "tieu_chi": tc}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path(a.out) / "SO_SANH.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
