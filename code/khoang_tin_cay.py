# -*- coding: utf-8 -*-
"""
(H2) Khoảng tin cậy bootstrap theo MẪU TEST cho giảm FP và số TP sót, ngưỡng GIỮ CỐ ĐỊNH theo val.

Đầu vào: một hay nhiều nhóm run cùng benchmark. Mỗi run cần `danh_gia/diem_test_DL.csv` và `danh_gia/ket_qua.json`
(do evaluate.py --ket-hop ghi). Điểm TF-IDF (B2) trên test được tính lại giống hệt evaluate.py (cùng vectorizer,
cùng hồi quy logistic, không ngẫu nhiên) rồi kiểm tra khớp với ket_qua.json. DL + TF-IDF = trung bình xác suất.

Bootstrap: lấy mẫu có hoàn lại các incident test (2.000 lần, seed cố định). Cùng một mẫu dùng cho mọi phương pháp và
mọi seed, nên so sánh cặp (DL − TF-IDF) là so sánh trên cùng mẫu. Mỗi lần tính:
  - giảm FP (%) và số TP sót của DL, TF-IDF, DL + TF-IDF ở ngưỡng recall 100% đã chọn trên val;
  - trung bình theo seed của giảm FP (gộp nhóm) và hiệu DL − TF-IDF, (DL + TF-IDF) − TF-IDF, DL − (DL + TF-IDF).
In KTC 95% (phân vị 2,5–97,5) và xác suất "TP sót = 0" qua các lần bootstrap.

  .venv\\Scripts\\python.exe -X utf8 code\\khoang_tin_cay.py --nhom "v4=pub_v4_cs2_n12000:n2_v4_cs2_s2026,n2_v4_cs2_s1" --out runs\\h2_ktc
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]

PP = ("DL", "TF-IDF", "DL + TF-IDF")


def doc_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def diem_tfidf(bench, cache_dir):
    """Điểm B2 trên test (id -> điểm), giống evaluate.py. Lưu cache để các nhóm cùng benchmark dùng lại."""
    cache = Path(cache_dir) / f"tfidf_test_{Path(bench).name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from evaluate import win_text, yhard
    from train import load_rows
    tr, te = load_rows(str(Path(bench) / "train.jsonl")), load_rows(str(Path(bench) / "test.jsonl"))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
    lr2 = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(vec.fit_transform(win_text(tr)), yhard(tr))
    s = lr2.predict_proba(vec.transform(win_text(te)))[:, 1]
    d = {r["id"]: float(x) for r, x in zip(te, s)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d), encoding="utf-8")
    return d


def nguong(kq, tien_to):
    for r in kq["ket_qua"]:
        if r["phuong_phap"].startswith(tien_to):
            return r["recall_val100"]["nguong"], r["recall_val100"]
    raise KeyError(tien_to)


def doc_run(run, tfidf):
    d = ROOT / "runs" / run / "danh_gia"
    kq = json.loads((d / "ket_qua.json").read_text(encoding="utf-8"))
    with open(d / "diem_test_DL.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    y = np.array([int(r["nhan"]) for r in rows])
    dl = np.array([float(r["diem"]) for r in rows])
    b2 = np.array([tfidf[i] for i in ids])
    t_dl, m_dl = nguong(kq, "DL ")
    t_b2, m_b2 = nguong(kq, "B2 ")
    t_kh, m_kh = nguong(kq, "C3 DL + B2: trung bình xác suất")
    diem = {"DL": dl, "TF-IDF": b2, "DL + TF-IDF": (dl + b2) / 2}
    thr = {"DL": t_dl, "TF-IDF": t_b2, "DL + TF-IDF": t_kh}
    goc = {"DL": m_dl, "TF-IDF": m_b2, "DL + TF-IDF": m_kh}
    # kiểm tra: tính lại trên toàn bộ test phải khớp ket_qua.json (CSV làm tròn 6 chữ số -> cho phép lệch rất nhỏ)
    for p in PP:
        fp_con = int(((diem[p] >= thr[p]) & (y == 0)).sum())
        sot = int(((diem[p] < thr[p]) & (y == 1)).sum())
        if abs(fp_con - goc[p]["FP_con"]) > 1 or sot != goc[p]["TP_sot"]:
            print(f"[!] {run} {p}: tính lại FP_con={fp_con}, sót={sot}; ket_qua.json FP_con={goc[p]['FP_con']}, "
                  f"sót={goc[p]['TP_sot']}")
    return ids, y, diem, thr


def ktc(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhom", nargs="+", required=True, help='"tên=benchmark:run1,run2,..." (benchmark trong data/processed)')
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tat_ca, L = {}, []
    for g in a.nhom:
        ten, rest = g.split("=", 1)
        bench, runs = rest.split(":", 1)
        runs = [r for r in runs.split(",") if r]
        tfidf = diem_tfidf(ROOT / "data" / "processed" / bench, out)
        data = [doc_run(r, tfidf) for r in runs]
        ids0 = data[0][0]
        for ids, *_ in data:
            assert ids == ids0, "các run trong một nhóm phải cùng tập test, cùng thứ tự"
        y = data[0][1]
        n = len(y)
        rng = np.random.default_rng(a.seed)
        giam = {p: np.zeros((a.n_boot, len(runs))) for p in PP}
        sot = {p: np.zeros((a.n_boot, len(runs)), int) for p in PP}
        for b in range(a.n_boot):
            i = rng.integers(0, n, n)
            yb = y[i]
            N = int((yb == 0).sum())
            for k, (_, _, diem, thr) in enumerate(data):
                for p in PP:
                    giu = diem[p][i] >= thr[p]
                    giam[p][b, k] = 100 * (1 - int((giu & (yb == 0)).sum()) / N)
                    sot[p][b, k] = int((~giu & (yb == 1)).sum())
        kq = {"benchmark": bench, "runs": runs, "n_test": n, "TP_test": int(y.sum()), "n_boot": a.n_boot, "theo_run": {}, "gop": {}}
        for k, r in enumerate(runs):
            _, _, diem, thr = data[k]
            kq["theo_run"][r] = {p: {"giam_FP_%": float(100 * (1 - ((diem[p] >= thr[p]) & (y == 0)).sum() / (y == 0).sum())),
                                     "giam_FP_KTC95": ktc(giam[p][:, k]),
                                     "P_TP_sot_0": float((sot[p][:, k] == 0).mean()),
                                     "TP_sot_TB_boot": float(sot[p][:, k].mean())} for p in PP}
            kq["theo_run"][r]["hieu_DL_tru_TFIDF"] = ktc(giam["DL"][:, k] - giam["TF-IDF"][:, k])
        tb = {p: giam[p].mean(axis=1) for p in PP}     # trung bình theo seed, mỗi lần bootstrap
        diem0 = {p: np.mean([kq["theo_run"][r][p]["giam_FP_%"] for r in runs]) for p in PP}
        kq["gop"] = {p: {"giam_FP_TB_seed": float(diem0[p]), "KTC95": ktc(tb[p]),
                         "P_moi_seed_0_sot": float((sot[p] == 0).all(axis=1).mean())} for p in PP}
        cap = [("DL", "TF-IDF"), ("DL + TF-IDF", "TF-IDF"), ("DL", "DL + TF-IDF")]
        kq["gop"]["hieu"] = {f"({x}) − ({z})" if "+" in x + z else f"{x} − {z}": {"diem": float(diem0[x] - diem0[z]), "KTC95": ktc(tb[x] - tb[z]),
                                            "P_hieu_duong": float((tb[x] - tb[z] > 0).mean())} for x, z in cap}
        tat_ca[ten] = kq
        L += [f"### {ten} ({bench}; {len(runs)} run; test {n} incident, {int(y.sum())} TP; bootstrap {a.n_boot} lần)", "",
              "| Phương pháp | Giảm FP % TB theo seed | KTC 95% (bootstrap test) | P(mọi seed 0 TP sót) |", "|---|---|---|---|"]
        for p in PP:
            gp = kq["gop"][p]
            L.append(f"| {p} | {gp['giam_FP_TB_seed']:.1f} | {gp['KTC95'][0]:.1f} – {gp['KTC95'][1]:.1f} | {gp['P_moi_seed_0_sot']:.3f} |")
        L += ["", "| So sánh cặp (cùng mẫu bootstrap) | Hiệu (điểm %) | KTC 95% | P(hiệu > 0) |", "|---|---|---|---|"]
        for c, v in kq["gop"]["hieu"].items():
            L.append(f"| {c} | {v['diem']:+.1f} | {v['KTC95'][0]:+.1f} – {v['KTC95'][1]:+.1f} | {v['P_hieu_duong']:.3f} |")
        L += ["", "| Run | DL: giảm FP % [KTC 95%] / P(0 sót) | TF-IDF | DL + TF-IDF | DL − TF-IDF [KTC 95%] |", "|---|---|---|---|---|"]
        for r in runs:
            t = kq["theo_run"][r]
            o = lambda p: f"{t[p]['giam_FP_%']:.1f} [{t[p]['giam_FP_KTC95'][0]:.1f}–{t[p]['giam_FP_KTC95'][1]:.1f}] / {t[p]['P_TP_sot_0']:.2f}"  # noqa: E731
            h = t["hieu_DL_tru_TFIDF"]
            L.append(f"| {r} | {o('DL')} | {o('TF-IDF')} | {o('DL + TF-IDF')} | {h[0]:+.1f} – {h[1]:+.1f} |")
        L.append("")
    L += ["Ngưỡng mỗi phương pháp giữ cố định (recall 100% trên val, lấy từ ket_qua.json); chỉ lấy mẫu lại tập test.",
          "P(0 sót) là tỉ lệ lần bootstrap mà phương pháp không sót TP nào; với ngưỡng recall 100% trên val, "
          "một TP test có điểm dưới ngưỡng sẽ xuất hiện trong khoảng 63% mẫu bootstrap."]
    (out / "KTC.md").write_text("\n".join(L), encoding="utf-8")
    (out / "ktc.json").write_text(json.dumps(tat_ca, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
