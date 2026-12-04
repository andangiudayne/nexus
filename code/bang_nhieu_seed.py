# -*- coding: utf-8 -*-
"""
(N2) Bảng kết quả NHIỀU SEED: gom <run>/danh_gia/ket_qua.json (evaluate.py --ket-hop) của nhiều seed thành một bảng.

  python -X utf8 code\\bang_nhieu_seed.py --out runs\\n2_bang \\
      --nhom "Nhãn v4=runs\\n2_v4_cs2_s2026,runs\\n2_v4_cs2_s1,runs\\n2_v4_cs2_s2,runs\\n2_v4_cs2_s3,runs\\n2_v4_cs2_s4"

Mỗi nhóm (một benchmark) một bảng: dòng là phương pháp (B0, B1, B2, DL, DL+TF-IDF), cột là
PR-AUC (trung bình ± độ lệch chuẩn), TP sót theo từng seed (vd. 0/0/0/1/0), giảm FP @recall 100% (ngưỡng chọn trên val):
trung bình ± độ lệch chuẩn, nhỏ nhất, lớn nhất. Độ lệch chuẩn là độ lệch chuẩn mẫu (n-1).
Thư mục run có thể trỏ thẳng tới thư mục đánh giá (chứa ket_qua.json) hoặc tới thư mục run (khi đó dùng danh_gia/).
"""
import argparse
import json
import statistics as st
from pathlib import Path

PHUONG_PHAP = [("B0", "B0 DLP mặc định"), ("B1", "B1 vector luật + LR"), ("B2", "B2 TF-IDF ký tự + LR"),
               ("DL", "DL HybridMIL"), ("C3 DL + B2: trung bình xác suất", "DL + TF-IDF (trung bình xác suất)")]


def doc_ket_qua(d, muc_tieu="recall_val100"):
    p = Path(d)
    f = p / "ket_qua.json" if (p / "ket_qua.json").exists() else p / "danh_gia" / "ket_qua.json"
    k = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for tien_to, _ in PHUONG_PHAP:
        r = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(tien_to)]
        out[tien_to] = r[0][muc_tieu] if r else None
    out["_tp_sot_DL"] = k.get("tp_bi_sot_DL", [])
    return out


def tk(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"tb": st.mean(xs), "dlc": st.stdev(xs) if len(xs) > 1 else 0.0, "min": min(xs), "max": max(xs), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhom", nargs="+", required=True, help='"tên benchmark=run1,run2,..." (mỗi run một seed)')
    ap.add_argument("--out", default=None, help="thư mục ghi BANG.md và bang.json")
    ap.add_argument("--muc-tieu", default="recall_val100", help="khóa trong ket_qua.json (recall_val100 / recall_val99)")
    a = ap.parse_args()
    md, js = [], {}
    for nhom in a.nhom:
        ten, ds = nhom.split("=", 1)
        runs = [x for x in ds.split(",") if x]
        kq = [doc_ket_qua(r, a.muc_tieu) for r in runs]
        md += [f"### {ten} ({len(runs)} seed)", "",
               "| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (từng seed) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất | Lớn nhất |",
               "|---|---|---|---|---|---|"]
        js[ten] = {"runs": runs, "phuong_phap": {}}
        for tien_to, nhan in PHUONG_PHAP:
            ms = [k[tien_to] for k in kq]
            if all(m is None for m in ms):
                continue
            pr = tk([m["PR_AUC"] for m in ms if m])
            fp = tk([m["giam_FP_%"] for m in ms if m])
            sot = "/".join(str(m["TP_sot"]) if m else "-" for m in ms)
            md.append(f"| {nhan} | {pr['tb']:.4f} ± {pr['dlc']:.4f} | {sot} | {fp['tb']:.1f} ± {fp['dlc']:.1f} | "
                      f"{fp['min']:.1f} | {fp['max']:.1f} |")
            js[ten]["phuong_phap"][nhan] = {"PR_AUC": pr, "giam_FP_%": fp, "TP_sot": [m["TP_sot"] if m else None for m in ms],
                                            "nguong": [m["nguong"] if m else None for m in ms]}
        js[ten]["tp_bi_sot_DL"] = {r: k["_tp_sot_DL"] for r, k in zip(runs, kq)}
        md += ["", f"Thứ tự seed trong cột TP sót: {', '.join(Path(r).name for r in runs)}. Ngưỡng mỗi phương pháp = ngưỡng cao "
               f"nhất giữ 100% TP trên VAL ({a.muc_tieu}); số đo trên TEST. B0/B1/B2 không phụ thuộc seed của DL.", ""]
    s = "\n".join(md)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "BANG.md").write_text(s, encoding="utf-8")
        (o / "bang.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
