# -*- coding: utf-8 -*-
"""
(H1) Bảng kết quả trên các cách chia dữ liệu mới (`build_public_bench.py --muoi-chia chia{1,2,3}`).

Gom runs/h1_<nhãn>_chia<k>_s<seed>/danh_gia/ket_qua.json thành:
  - một dòng cho mỗi (cách chia, phương pháp): TP sót từng seed, giảm FP từng seed, TB;
  - một dòng gộp 9 run (3 cách chia × 3 seed) cho mỗi phương pháp;
  - dòng "chia cũ" lấy từ N2 (3 seed 2026/1/2) để so sánh.
Ghi thêm: số TP bị nhãn v4 đổi thành FP ở mỗi cách chia (stats.json), và 10 TP có điểm DL thấp nhất trên test của
mỗi cách chia (seed 2026) kèm loại nội dung và đoạn cửa sổ đầu, để xem bằng mắt.

  .venv\\Scripts\\python.exe -X utf8 code\\bang_chia_lai.py --out runs\\h1_bang
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PP = [("B1", "B1 vector luật + LR"), ("B2", "B2 TF-IDF"), ("DL", "DL HybridMIL"),
      ("C3 DL + B2: trung bình xác suất", "DL + TF-IDF")]
SEEDS = (2026, 1, 2)
CU = {"v4": ("pub_v4_cs2_n12000", ["n2_v4_cs2_s2026", "n2_v4_cs2_s1", "n2_v4_cs2_s2"]),
      "v2": ("pub_v2_n12000_c5", ["c5_cua_so_v2", "c5_cua_so_v2_seed1", "c5_cua_so_v2_seed2"])}


def doc_kq(run):
    p = ROOT / "runs" / run / "danh_gia" / "ket_qua.json"
    if not p.exists():
        return None
    k = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for tt, _ in PP:
        r = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(tt)]
        out[tt] = r[0]["recall_val100"] if r else None
    return out


def f1(x):
    return f"{x:.1f}".replace(".", ",")


def dong(ten, kqs, tt):
    ms = [k[tt] for k in kqs if k and k.get(tt)]
    if not ms:
        return None, None
    fp = [m["giam_FP_%"] for m in ms]
    sot = [m["TP_sot"] for m in ms]
    tb = st.mean(fp)
    dl = st.stdev(fp) if len(fp) > 1 else 0.0
    return (f"{'/'.join(map(str, sot))}", f"{f1(tb)} ± {f1(dl)}", f"{f1(min(fp))} – {f1(max(fp))}",
            f"{st.mean(m['PR_AUC'] for m in ms):.4f}".replace(".", ",")), {"sot": sot, "giam_FP": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "h1_bang"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L, js = [], {}
    for nh in ("v4", "v2"):
        js[nh] = {}
        L += [f"### Nhãn {nh}: chia cũ (N2, 3 seed) và 3 cách chia mới (mỗi cách 3 seed: 2026/1/2)", "",
              "| Cách chia | Test (TP / FP) | Phương pháp | PR-AUC (TB) | TP sót (2026/1/2) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất – lớn nhất |",
              "|---|---|---|---|---|---|---|"]
        nhom = [("cũ (N2)", CU[nh][0], CU[nh][1])] + [(f"chia{k}", f"h1_{nh}_chia{k}", [f"h1_{nh}_chia{k}_s{s}" for s in SEEDS])
                                                     for k in (1, 2, 3)]
        tat_ca_moi = []
        for ten, bench, runs in nhom:
            kqs = [doc_kq(r) for r in runs]
            stt = json.loads((ROOT / "data" / "processed" / bench / "stats.json").read_text(encoding="utf-8"))
            ntp = stt["tp"]["test"]
            nfp = stt["so_luong"]["test"] - ntp
            js[nh][ten] = {"bench": bench, "runs": runs, "test_TP": ntp, "test_FP": nfp,
                           "v4_doi_nhan": {sp: stt["chi_tiet"].get(f"v4_doi_nhan_{sp}", 0) for sp in ("train", "val", "test")}}
            if ten != "cũ (N2)":
                tat_ca_moi += kqs
            for tt, nhan in PP:
                o, raw = dong(ten, kqs, tt)
                if o is None:
                    continue
                js[nh][ten][nhan] = raw
                L.append(f"| {ten} | {ntp} / {nfp} | {nhan} | {o[3]} | {o[0]} | {o[1]} | {o[2]} |")
        for tt, nhan in PP:
            o, raw = dong("gộp", tat_ca_moi, tt)
            if o is None:
                continue
            js[nh]["gop_9_run"] = js[nh].get("gop_9_run", {})
            js[nh]["gop_9_run"][nhan] = raw
            L.append(f"| **gộp 3 cách chia mới (9 run)** | – | {nhan} | {o[3]} | {sum(raw['sot'])} TP trên {len(raw['sot'])} run | "
                     f"{o[1]} | {o[2]} |")
        L += ["", "TP → FP do nhãn v4 (train / val / test): " + "; ".join(
            f"{t}: {v['v4_doi_nhan']['train']} / {v['v4_doi_nhan']['val']} / {v['v4_doi_nhan']['test']}"
            for t, v in js[nh].items() if isinstance(v, dict) and "v4_doi_nhan" in v), ""]

    # 10 TP điểm DL thấp nhất trên test (nhãn v4, seed 2026) mỗi cách chia
    L += ["### 10 TP có điểm DL thấp nhất trên test (nhãn v4, seed 2026)", ""]
    for k in (1, 2, 3):
        run = ROOT / "runs" / f"h1_v4_chia{k}_s2026" / "danh_gia"
        if not (run / "diem_test_DL.csv").exists():
            continue
        kq = json.loads((run / "ket_qua.json").read_text(encoding="utf-8"))
        t_dl = [x for x in kq["ket_qua"] if x["phuong_phap"].startswith("DL ")][0]["recall_val100"]["nguong"]
        with open(run / "diem_test_DL.csv", encoding="utf-8-sig") as f:
            d = {r["id"]: float(r["diem"]) for r in csv.DictReader(f) if r["nhan"] == "1"}
        rows = {}
        for x in open(ROOT / "data" / "processed" / f"h1_v4_chia{k}" / "test.jsonl", encoding="utf-8"):
            r = json.loads(x)
            if r["id"] in d:
                rows[r["id"]] = r
        thap = sorted(d, key=d.get)[:10]
        L += [f"**chia{k}** (ngưỡng DL {t_dl:.4f}):", "", "| id | điểm DL | loại | nguồn | cửa sổ đầu (rút gọn) |", "|---|---|---|---|---|"]
        mau = []
        for i in thap:
            r = rows[i]
            w = (r["windows"][0]["window"] if r.get("windows") else "").replace("\n", " ⏎ ").replace("|", "¦")
            j = w.find("⟦")
            ngan = w[max(0, j - 60):j + 140] if j >= 0 else w[:200]
            L.append(f"| {i} | {d[i]:.4f} | {r['meta'].get('kind')} | {r.get('source')} | `{ngan}` |")
            mau.append({"id": i, "diem": d[i], "loai": r["meta"].get("kind"), "windows": r.get("windows")})
        (out / f"tp_thap_chia{k}.json").write_text(json.dumps(mau, ensure_ascii=False, indent=1), encoding="utf-8")
        L.append("")
    (out / "BANG.md").write_text("\n".join(L), encoding="utf-8")
    (out / "bang.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
