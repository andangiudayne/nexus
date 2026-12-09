# -*- coding: utf-8 -*-
"""
(K2) Ensemble nhiều seed, lưới an toàn và lề cho ngưỡng — chống "ngưỡng recall 100% mong manh".

Hai bước:
  1) cham: chấm lại điểm DL (một run) và TF-IDF (B2, giống hệt evaluate.py) trên VAL và TEST, lưu
     runs/k2_diem/<run>/diem_{val,test}.csv (cột id,nhan,dl,tfidf). evaluate.py chỉ lưu điểm test nên cần bước này.
     Kiểm tra: ngưỡng và số TP sót / FP còn lại tính lại phải khớp ket_qua.json của run.
  2) tinh: đọc điểm đã lưu, tính mọi phương pháp ứng viên của docs/quy_trinh_chot.md (mục 3), áp luật chọn (mục 4),
     ghi bảng + json; tuỳ chọn bootstrap KTC cho một phương pháp so với TF-IDF (mục 6, dùng ở K4).

  .venv\\Scripts\\python.exe -X utf8 code\\ket_hop_nang_cao.py cham --bench data\\processed\\pub_v4_cs2_n12000 --runs n2_v4_cs2_s2026 n2_v4_cs2_s1
  .venv\\Scripts\\python.exe -X utf8 code\\ket_hop_nang_cao.py tinh --nhom "cu=n2_v4_cs2_s2026,n2_v4_cs2_s1,n2_v4_cs2_s2" ^
        --them "cu=n2_v4_cs2_s3,n2_v4_cs2_s4" --nhom "chia1=h1_v4_chia1_s2026,h1_v4_chia1_s1,h1_v4_chia1_s2" ... --out runs\\k2_bang_v4

Tập giữ kín (benchmark tên bắt đầu bằng k1_) chỉ được chấm khi có cờ --giu-kin-k4 (chỉ dùng ở K4).
Tập giữ kín vòng 2 (tên bắt đầu bằng vong2_) chỉ được chấm khi có cờ --giu-kin-vong2 (chỉ dùng ở V4).
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
DIEM = ROOT / "runs" / "k2_diem"
LE = (0.5, 0.2, 0.1)
EPS = 1e-6


# ------------------------------------------------------------------ bước 1: chấm điểm
def tfidf_diem(bench):
    """Điểm B2 trên val và test (dict id -> điểm), giống hệt evaluate.py. Cache theo benchmark."""
    cache = DIEM / "_tfidf" / f"{Path(bench).name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from evaluate import win_text, yhard
    from train import load_rows
    tr = load_rows(str(Path(bench) / "train.jsonl"))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)
    lr2 = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(vec.fit_transform(win_text(tr)), yhard(tr))
    out = {}
    for sp in ("val", "test"):
        rows = load_rows(str(Path(bench) / f"{sp}.jsonl"))
        out[sp] = {r["id"]: float(x) for r, x in zip(rows, lr2.predict_proba(vec.transform(win_text(rows)))[:, 1])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def cham(a):
    # chốt chặn tập giữ kín: kiểm tra TRƯỚC mọi import nặng, nạp model hay đọc file
    ten_bench = Path(a.bench).name
    if ten_bench.startswith("k1_") and not a.giu_kin_k4:
        sys.exit("[!] Tập giữ kín: chỉ chấm ở K4 (thêm --giu-kin-k4).")
    if ten_bench.startswith("vong2_") and not a.giu_kin_vong2:
        sys.exit("[!] Tập giữ kín vòng 2 (vong2_…): chỉ chấm ở V4 (thêm --giu-kin-vong2).")
    import torch
    from torch.utils.data import DataLoader
    import metrics as M
    from data import IncidentDataset, make_collate
    from evaluate import load_model, yhard
    from train import load_rows, predict
    bench = Path(a.bench)
    tf = tfidf_diem(bench)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    va, te = load_rows(str(bench / "val.jsonl")), load_rows(str(bench / "test.jsonl"))
    for run in a.runs:
        od = DIEM / run
        if (od / "diem_test.csv").exists() and not a.lam_lai:
            print(f"[i] {run}: đã có điểm, bỏ qua")
            continue
        model, tok, cfg = load_model(str(ROOT / "runs" / run / "best"), device)
        collate = make_collate(tok, cfg["k"], cfg["max_len"])
        mk = lambda rows: DataLoader(IncidentDataset(rows, cfg["rule_names"], tok, cfg["k"], cfg["max_len"]),  # noqa: E731
                                     batch_size=16, collate_fn=collate)
        res = {}
        with torch.no_grad():
            for sp, rows in (("val", va), ("test", te)):
                s, _, ids = predict(model, mk(rows), device)
                y = {r["id"]: int(v) for r, v in zip(rows, yhard(rows))}
                res[sp] = [(i, y[i], float(x), tf[sp][i]) for i, x in zip(ids, s)]
        od.mkdir(parents=True, exist_ok=True)
        for sp, rr in res.items():
            with open(od / f"diem_{sp}.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "nhan", "dl", "tfidf"])
                for i, y, d, t in rr:
                    w.writerow([i, y, f"{d:.8g}", f"{t:.8g}"])
        # kiểm tra khớp ket_qua.json (nếu có)
        kqp = ROOT / "runs" / run / "danh_gia" / "ket_qua.json"
        if kqp.exists():
            kq = json.loads(kqp.read_text(encoding="utf-8"))
            yv = np.array([r[1] for r in res["val"]]); yt = np.array([r[1] for r in res["test"]])
            sv = {"DL ": np.array([r[2] for r in res["val"]]), "B2 ": np.array([r[3] for r in res["val"]])}
            st = {"DL ": np.array([r[2] for r in res["test"]]), "B2 ": np.array([r[3] for r in res["test"]])}
            sv["C3 DL + B2: trung bình xác suất"] = (sv["DL "] + sv["B2 "]) / 2
            st["C3 DL + B2: trung bình xác suất"] = (st["DL "] + st["B2 "]) / 2
            for k in sv:
                g = next(r["recall_val100"] for r in kq["ket_qua"] if r["phuong_phap"].startswith(k))
                t = M.thr_for_recall(sv[k], yv, 1.0)
                m = M.at_threshold(st[k], yt, t)
                ok = abs(t - g["nguong"]) < 1e-4 and m["TP_sot"] == g["TP_sot"] and abs(m["FP_con"] - g["FP_con"]) <= 1
                print(f"[{'ok' if ok else '!!'}] {run} {k.strip()}: ngưỡng {t:.5f} (gốc {g['nguong']:.5f}) "
                      f"sót {m['TP_sot']} (gốc {g['TP_sot']}) FP còn {m['FP_con']} (gốc {g['FP_con']})")
        del model
        torch.cuda.empty_cache()
        print(f"[i] {run}: đã lưu {od}", flush=True)


# ------------------------------------------------------------------ bước 2: tính phương pháp
def doc(run, sp):
    with open(DIEM / run / f"diem_{sp}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["id"])
    return ([r["id"] for r in rows], np.array([int(r["nhan"]) for r in rows]),
            np.array([float(r["dl"]) for r in rows]), np.array([float(r["tfidf"]) for r in rows]))


def nguong100(s, y):
    return float(np.min(s[y == 1]) - EPS)


def do(giu, y):
    """giu: mảng bool alert được giữ trên test."""
    N = int((y == 0).sum())
    return {"TP_sot": int((~giu & (y == 1)).sum()), "FP_con": int((giu & (y == 0)).sum()), "so_FP": N,
            "so_TP": int((y == 1).sum()), "giam_FP": 100 * (1 - int((giu & (y == 0)).sum()) / N)}


def phuong_phap_nhom(runs):
    """Trả về (y_test, {tên: [quyết định giữ trên test của từng đơn vị]}, đơn vị: 'run' hoặc 'chia', ngưỡng, điểm)."""
    V = [doc(r, "val") for r in runs]
    T = [doc(r, "test") for r in runs]
    for v, t in zip(V[1:], T[1:]):
        assert v[0] == V[0][0] and t[0] == T[0][0], "các run trong nhóm phải cùng val/test"
    yv, yt = V[0][1], T[0][1]
    tfv, tft = V[0][3], T[0][3]
    for v, t in zip(V, T):   # TF-IDF không phụ thuộc seed
        assert np.allclose(v[3], tfv, atol=1e-6) and np.allclose(t[3], tft, atol=1e-6)
    ens_v = np.mean([v[2] for v in V], axis=0)
    ens_t = np.mean([t[2] for t in T], axis=0)
    t_tf = nguong100(tfv, yv)
    t_ens = nguong100(ens_v, yv)
    giu_tf = tft >= t_tf
    giu_ens = ens_t >= t_ens
    pp, thr = {}, {"TFIDF": t_tf, "DL_ens": t_ens}
    pp["TFIDF"] = [giu_tf]
    pp["DL"] = [t[2] >= nguong100(v[2], yv) for v, t in zip(V, T)]
    pp["DL+TFIDF"] = [(t[2] + tft) / 2 >= nguong100((v[2] + tfv) / 2, yv) for v, t in zip(V, T)]
    pp["DL_ens"] = [giu_ens]
    t_et = nguong100((ens_v + tfv) / 2, yv)
    thr["DL_ens+TFIDF"] = t_et
    pp["DL_ens+TFIDF"] = [(ens_t + tft) / 2 >= t_et]
    pp["HOAC(DL_ens,TFIDF)"] = [giu_ens | giu_tf]
    for al in LE:
        t_le = al * float(np.min(ens_v[yv == 1]))
        thr[f"DL_ens@le{al}"] = t_le
        pp[f"DL_ens@le{al}"] = [ens_t >= t_le]
    for al in LE:
        pp[f"HOAC(DL_ens@le{al},TFIDF)"] = [(ens_t >= thr[f"DL_ens@le{al}"]) | giu_tf]
    diem = {"y_test": yt, "tfidf": tft, "ens": ens_t, "dl": [t[2] for t in T], "dl_val": [v[2] for v in V],
            "y_val": yv, "tfidf_val": tfv, "ids_test": T[0][0]}
    return yt, pp, thr, diem


THU_TU = ["TFIDF", "DL", "DL+TFIDF", "DL_ens", "DL_ens+TFIDF", "HOAC(DL_ens,TFIDF)"] + \
         [f"DL_ens@le{al}" for al in LE] + [f"HOAC(DL_ens@le{al},TFIDF)" for al in LE]
MOT_SEED = {"DL", "DL+TFIDF"}


def chon(tong):
    """Luật chọn của docs/quy_trinh_chot.md mục 4."""
    mn = min(tong[p]["tong_TP_sot"] for p in THU_TU)
    ung = [p for p in THU_TU if abs(tong[p]["tong_TP_sot"] - mn) < 1e-9]
    best = max(tong[p]["giam_FP_TB"] for p in ung)
    hoa = [p for p in ung if best - tong[p]["giam_FP_TB"] < 0.05]
    return hoa[0], ung


def bootstrap(nhom_data, pp_ten, n_boot, seed):
    """Hiệu giảm FP (pp_ten − TFIDF) theo cách chia và gộp; ngưỡng cố định, lấy mẫu lại test, so sánh cặp."""
    rng = np.random.default_rng(seed)
    kq, gop_h, gop_a, gop_b, sot0 = {}, [], [], [], []
    for ten, (yt, pp) in nhom_data.items():
        n = len(yt)
        H, A, B, S0 = [], [], [], []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            yb = yt[i]
            N = int((yb == 0).sum())
            ga = np.mean([100 * (1 - int((g[i] & (yb == 0)).sum()) / N) for g in pp[pp_ten]])
            gb = 100 * (1 - int((pp["TFIDF"][0][i] & (yb == 0)).sum()) / N)
            H.append(ga - gb); A.append(ga); B.append(gb)
            S0.append(all(int((~g[i] & (yb == 1)).sum()) == 0 for g in pp[pp_ten]))
        H, A, B = map(np.array, (H, A, B))
        kq[ten] = {"hieu": float(np.mean([do(g, yt)["giam_FP"] for g in pp[pp_ten]]) - do(pp["TFIDF"][0], yt)["giam_FP"]),
                   "hieu_KTC95": [float(np.percentile(H, 2.5)), float(np.percentile(H, 97.5))],
                   "chon_KTC95": [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))],
                   "tfidf_KTC95": [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))],
                   "P_0_sot": float(np.mean(S0))}
        gop_h.append(H); gop_a.append(A); gop_b.append(B); sot0.append(S0)
    Hg, Ag, Bg = np.mean(gop_h, axis=0), np.mean(gop_a, axis=0), np.mean(gop_b, axis=0)
    kq["gop"] = {"hieu": float(np.mean([kq[t]["hieu"] for t in nhom_data])),
                 "hieu_KTC95": [float(np.percentile(Hg, 2.5)), float(np.percentile(Hg, 97.5))],
                 "chon_KTC95": [float(np.percentile(Ag, 2.5)), float(np.percentile(Ag, 97.5))],
                 "tfidf_KTC95": [float(np.percentile(Bg, 2.5)), float(np.percentile(Bg, 97.5))],
                 "P_hieu_duong": float(np.mean(Hg > 0)),
                 "P_0_sot_moi_chia": float(np.mean(np.all(np.array(sot0), axis=0)))}
    return kq


def tinh(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    them = {}
    for g in a.them or []:
        ten, rr = g.split("=", 1)
        them[ten] = [r for r in rr.split(",") if r]
    bang, nhom_data, ds, tt = {}, {}, {}, {}
    for g in a.nhom:
        ten, rr = g.split("=", 1)
        runs = [r for r in rr.split(",") if r]
        yt, pp, thr, diem = phuong_phap_nhom(runs)
        nhom_data[ten] = (yt, pp)
        ds[ten] = diem
        b = {"runs": runs, "so_TP": int(yt.sum()), "so_FP": int((yt == 0).sum()), "nguong": thr, "pp": {}}
        for p in THU_TU:
            m = [do(gi, yt) for gi in pp[p]]
            b["pp"][p] = {"TP_sot": [x["TP_sot"] for x in m], "giam_FP": [x["giam_FP"] for x in m],
                          "FP_con": [x["FP_con"] for x in m],
                          "TP_sot_TB": float(np.mean([x["TP_sot"] for x in m])),
                          "giam_FP_TB": float(np.mean([x["giam_FP"] for x in m])),
                          "giam_FP_DLC": float(np.std([x["giam_FP"] for x in m], ddof=1)) if len(m) > 1 else 0.0}
        # seed thêm (chỉ báo cáo thêm cho phương pháp một seed)
        if ten in them:
            _, pp2, _, _ = phuong_phap_nhom(them[ten] + runs[:1])
            b["them"] = {p: [do(gi, yt) for gi in pp2[p][:len(them[ten])]] for p in MOT_SEED}
            b["them_runs"] = them[ten]
            # (K2.3) dao động: DL một seed (5 seed) so với ensemble 3 seed (mọi tổ hợp 3/5 seed)
            tat = runs + them[ten]
            Vs = {r: doc(r, "val") for r in tat}
            Ts = {r: doc(r, "test") for r in tat}
            yv = Vs[tat[0]][1]
            mot = [do(Ts[r][2] >= nguong100(Vs[r][2], yv), yt) for r in tat]
            ens = []
            for c in itertools.combinations(tat, 3):
                ev = np.mean([Vs[r][2] for r in c], axis=0)
                et = np.mean([Ts[r][2] for r in c], axis=0)
                ens.append(do(et >= nguong100(ev, yv), yt))
            b["dao_dong"] = {"DL_5_seed": {"giam_FP": [x["giam_FP"] for x in mot], "TP_sot": [x["TP_sot"] for x in mot]},
                             "DL_ens_3/5": {"giam_FP": [x["giam_FP"] for x in ens], "TP_sot": [x["TP_sot"] for x in ens]}}
        bang[ten] = b
    tong = {}
    for p in THU_TU:
        tong[p] = {"tong_TP_sot": float(sum(bang[t]["pp"][p]["TP_sot_TB"] for t in bang)),
                   "giam_FP_TB": float(np.mean([bang[t]["pp"][p]["giam_FP_TB"] for t in bang])),
                   "so_tap_0_sot": int(sum(bang[t]["pp"][p]["TP_sot_TB"] == 0 for t in bang)),
                   "so_don_vi_0_sot": int(sum(sum(x == 0 for x in bang[t]["pp"][p]["TP_sot"]) for t in bang)),
                   "so_don_vi": int(sum(len(bang[t]["pp"][p]["TP_sot"]) for t in bang)),
                   "tong_TP_sot_luot": int(sum(sum(bang[t]["pp"][p]["TP_sot"]) for t in bang))}
        allv = [x for t in bang for x in bang[t]["pp"][p]["giam_FP"]]
        tong[p]["giam_FP_DLC_don_vi"] = float(np.std(allv, ddof=1)) if len(allv) > 1 else 0.0
    duoc_chon, ung = chon(tong)
    kq = {"bang": bang, "tong": tong, "duoc_chon": duoc_chon, "ung_vien_it_sot_nhat": ung}
    # (K4) phương pháp đã đăng ký trước ở quy_trinh_chot.md mục 7; luật áp trên chính tập này chỉ là hậu kiểm
    danh_dau = a.da_dang_ky or duoc_chon
    if a.da_dang_ky:
        assert a.da_dang_ky in THU_TU, a.da_dang_ky
        kq["da_dang_ky"] = a.da_dang_ky
        kq["luat_ap_tren_tap_nay_hau_kiem"] = kq.pop("duoc_chon")
    if a.boot_pp:
        kq["bootstrap"] = {"phuong_phap": a.boot_pp, "n_boot": a.n_boot, "seed": a.seed,
                           **bootstrap(nhom_data, a.boot_pp, a.n_boot, a.seed)}
    # TP bị sót (id, điểm) cho mọi phương pháp ensemble và DL một seed — để xem lại
    sot = {}
    for ten, (yt, pp) in nhom_data.items():
        d = ds[ten]
        sot[ten] = {p: sorted({d["ids_test"][j] for gi in pp[p] for j in np.where(~gi & (yt == 1))[0]}) for p in THU_TU}
    kq["tp_sot_id"] = sot
    (out / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    # ---- bảng markdown
    tens = list(bang)
    L = [f"# {a.tieu_de}", "",
         "TP sót: phương pháp một seed ghi theo từng seed (thứ tự seed như `runs`), phương pháp ensemble/lưới an toàn ghi một số "
         "cho mỗi cách chia. Giảm FP %: TB (± ĐLC qua seed nếu có).", "",
         "| Cách chia | test TP / FP | runs |", "|---|---|---|"]
    for t in tens:
        L.append(f"| {t} | {bang[t]['so_TP']} / {bang[t]['so_FP']} | {', '.join(bang[t]['runs'])} |")
    L += ["", "| Phương pháp | " + " | ".join(f"{t}: sót / giảm FP" for t in tens) +
          " | **Tổng TP sót** (TB seed) | Lượt sót / đơn vị có 0 sót | **Giảm FP TB** | ĐLC theo đơn vị |",
          "|---" * (len(tens) + 5) + "|"]
    for p in THU_TU:
        o = []
        for t in tens:
            m = bang[t]["pp"][p]
            gd = f"{m['giam_FP_TB']:.1f}" + (f" ± {m['giam_FP_DLC']:.1f}" if len(m["giam_FP"]) > 1 else "")
            o.append(f"{'/'.join(map(str, m['TP_sot']))} / {gd}")
        tg = tong[p]
        nhan_chon = "⟵ đăng ký trước (K0)" if a.da_dang_ky else "⟵ chọn"
        ten_p = f"**{p}** {nhan_chon}" if p == danh_dau else p
        L.append(f"| {ten_p} | " + " | ".join(o) + f" | {tg['tong_TP_sot']:.2f} | {tg['tong_TP_sot_luot']} / "
                 f"{tg['so_don_vi_0_sot']}/{tg['so_don_vi']} | {tg['giam_FP_TB']:.1f} | {tg['giam_FP_DLC_don_vi']:.1f} |")
    if a.da_dang_ky:
        L += ["", f"**Phương pháp đăng ký trước (quy_trinh_chot.md mục 7): {a.da_dang_ky}.** Dòng dưới chỉ là hậu kiểm "
              "(áp luật mục 4 trên chính tập này, sau khi đã xem kết quả); KHÔNG dùng để chọn lại phương pháp.", "",
              "Ngưỡng theo val (điểm xác suất): " + "; ".join(
                  f"{t}: TFIDF {bang[t]['nguong']['TFIDF']:.4f}, DL_ens {bang[t]['nguong']['DL_ens']:.4f}, "
                  + ", ".join(f"le{al} {bang[t]['nguong'][f'DL_ens@le{al}']:.4f}" for al in LE) for t in tens) + "."]
    L += ["", f"**{'Hậu kiểm — ' if a.da_dang_ky else ''}Luật chọn (quy trình K0, mục 4):** tổng TP sót nhỏ nhất = {tong[duoc_chon]['tong_TP_sot']:.2f} "
          f"(các phương pháp đạt: {', '.join(ung)}); trong đó giảm FP TB cao nhất: **{duoc_chon}** "
          f"({tong[duoc_chon]['giam_FP_TB']:.1f}%)."]
    for t in tens:
        if "them" in bang[t]:
            L += ["", f"Seed thêm của {t} ({', '.join(bang[t]['them_runs'])}), chỉ báo cáo thêm: " +
                  "; ".join(f"{p}: " + ", ".join(f"sót {x['TP_sot']} / {x['giam_FP']:.1f}%" for x in bang[t]["them"][p])
                            for p in sorted(MOT_SEED))]
        if "dao_dong" in bang[t]:
            dd = bang[t]["dao_dong"]
            a1, a2 = np.array(dd["DL_5_seed"]["giam_FP"]), np.array(dd["DL_ens_3/5"]["giam_FP"])
            L += ["", f"Dao động trên {t}: DL một seed (5 seed) giảm FP {a1.mean():.1f} ± {a1.std(ddof=1):.1f} "
                  f"(min {a1.min():.1f}), TP sót {dd['DL_5_seed']['TP_sot']}; DL_ens 3 seed (10 tổ hợp 3/5 seed) "
                  f"{a2.mean():.1f} ± {a2.std(ddof=1):.1f} (min {a2.min():.1f}), TP sót tổng {sum(dd['DL_ens_3/5']['TP_sot'])} "
                  f"trên 10 tổ hợp."]
    if a.boot_pp:
        bs = kq["bootstrap"]
        L += ["", f"## Bootstrap: {a.boot_pp} − TFIDF ({a.n_boot} lần, seed {a.seed}, ngưỡng cố định theo val)", "",
              "| Cách chia | Hiệu giảm FP (điểm %) | KTC 95% | KTC 95% của phương pháp | KTC 95% TF-IDF | P(0 sót) |",
              "|---|---|---|---|---|---|"]
        for t in tens + ["gop"]:
            v = bs[t]
            L.append(f"| {t} | {v['hieu']:+.1f} | {v['hieu_KTC95'][0]:+.1f} – {v['hieu_KTC95'][1]:+.1f} | "
                     f"{v['chon_KTC95'][0]:.1f} – {v['chon_KTC95'][1]:.1f} | {v['tfidf_KTC95'][0]:.1f} – {v['tfidf_KTC95'][1]:.1f} | "
                     f"{v.get('P_0_sot', v.get('P_0_sot_moi_chia')):.3f} |")
        L.append(f"\nP(hiệu gộp > 0) = {bs['gop']['P_hieu_duong']:.3f}.")
    L += ["", "TP bị sót (id) theo phương pháp:", ""]
    for t in tens:
        for p in THU_TU:
            if sot[t][p]:
                L.append(f"- {t} / {p}: {', '.join(sot[t][p])}")
    (out / "BANG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.da_dang_ky:
        bang_k4(bang, tong, tens, a.da_dang_ky, out / "BANG_K4.md", a.tieu_de)
    if a.hinh:
        ve_hinh(tong, danh_dau, a.hinh, a.tieu_de)


def bang_k4(bang, tong, tens, dk, path, tieu_de):
    """(K4, quy_trinh_chot.md mục 6.5) mỗi cách chia một dòng + dòng gộp; cột: test TP/FP, rồi TP sót / giảm FP từng
    phương pháp. Hai bảng (phương pháp #1–6 và #7–12) cho dễ đọc."""
    def o(t, p):
        m = bang[t]["pp"][p]
        gd = f"{m['giam_FP_TB']:.1f}" + (f" ± {m['giam_FP_DLC']:.1f}" if len(m["giam_FP"]) > 1 else "")
        return f"{'/'.join(map(str, m['TP_sot']))} / {gd}"

    def g(p):
        tg = tong[p]
        don = "9 run" if p in MOT_SEED else "n = 3"
        return (f"{tg['tong_TP_sot']:.2f} (0 sót: {tg['so_don_vi_0_sot']}/{tg['so_don_vi']}) / "
                f"{tg['giam_FP_TB']:.1f} ± {tg['giam_FP_DLC_don_vi']:.1f} ({don})")
    L = [f"# {tieu_de} — bảng K4", "",
         "Ô: TP sót / giảm FP %. Phương pháp một seed (DL, DL+TFIDF): TP sót từng seed 2026/1/2, giảm FP TB ± ĐLC qua "
         "3 seed. Dòng gộp: tổng TP sót (TB qua seed với phương pháp một seed), số đơn vị có 0 sót, giảm FP TB ± ĐLC "
         f"(qua 9 run hoặc 3 cách chia). Phương pháp đăng ký trước: **{dk}** (in đậm)."]
    for nhom in (THU_TU[:6], THU_TU[6:]):
        L += ["", "| Cách chia | test TP / FP | " + " | ".join(f"**{p}**" if p == dk else p for p in nhom) + " |",
              "|---" * (len(nhom) + 2) + "|"]
        for t in tens:
            L.append(f"| {t} | {bang[t]['so_TP']} / {bang[t]['so_FP']} | " + " | ".join(o(t, p) for p in nhom) + " |")
        L.append(f"| **gộp** | {sum(bang[t]['so_TP'] for t in tens)} / {sum(bang[t]['so_FP'] for t in tens)} | "
                 + " | ".join(g(p) for p in nhom) + " |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def ve_hinh(tong, duoc_chon, path, tieu_de):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=150)
    mau = {"TFIDF": "#7f7f7f", "DL": "#1f77b4", "DL+TFIDF": "#17becf"}
    da_dat = []
    for p in THU_TU:
        x, y = tong[p]["giam_FP_TB"], tong[p]["tong_TP_sot"]
        c = mau.get(p, "#d62728" if p.startswith("HOAC") else "#2ca02c")
        ax.scatter(x, y, s=90 if p == duoc_chon else 45, c=c, edgecolors="k" if p == duoc_chon else "none", zorder=3)
        gan = sum(abs(x - x2) < 12 and abs(y - y2) < 0.6 for x2, y2 in da_dat)   # tránh chữ chồng nhau
        da_dat.append((x, y))
        ax.annotate(p + (" (chọn)" if p == duoc_chon else ""), (x, y), textcoords="offset points",
                    xytext=(5, 4 - 11 * gan), fontsize=7, fontweight="bold" if p == duoc_chon else "normal")
    ax.set_xlabel("Giảm FP trung bình trên 4 tập dev (%)")
    ax.set_ylabel("Tổng TP sót trên 4 tập dev\n(phương pháp một seed: trung bình 3 seed)")
    ax.set_title(tieu_de, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"[i] hình: {path}")


# ------------------------------------------------------------------ (V2) luật chọn vòng 2
SAN_FP = 80.0


def chon2(a):
    """Luật chọn vòng 2 (docs/quy_trinh_vong2.md mục 4), áp trên các tập chọn bằng điểm có sẵn (không huấn luyện):
    S = tổng TP sót (một seed: TB 3 seed mỗi tập), F = giảm FP TB qua tập, F_min = giảm FP nhỏ nhất qua tập (một seed:
    TB 3 seed mỗi tập trước). 1) loại F_min < 80%; 2) giữ S nhỏ nhất; 3) F cao nhất, chênh < 0,05 điểm thì số # nhỏ hơn;
    4) loại hết thì chọn TFIDF."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bang = {}
    for g in a.nhom:
        ten, rr = g.split("=", 1)
        runs = [r for r in rr.split(",") if r]
        if any(r.startswith("vong2_") for r in runs):
            sys.exit("[!] chon2 chỉ áp trên tập chọn; không dùng run vong2_.")
        yt, pp, _, _ = phuong_phap_nhom(runs)
        bang[ten] = {p: {"TP_sot_TB": float(np.mean([do(gi, yt)["TP_sot"] for gi in pp[p]])),
                         "giam_FP_TB": float(np.mean([do(gi, yt)["giam_FP"] for gi in pp[p]])),
                         "TP_sot": [do(gi, yt)["TP_sot"] for gi in pp[p]]} for p in THU_TU}
    tens = list(bang)
    tong = {}
    for i, p in enumerate(THU_TU, 1):
        f = [bang[t][p]["giam_FP_TB"] for t in tens]
        tong[p] = {"so": i, "S": float(sum(bang[t][p]["TP_sot_TB"] for t in tens)), "F": float(np.mean(f)),
                   "F_min": float(np.min(f)), "tap_F_min": tens[int(np.argmin(f))]}
    con = [p for p in THU_TU if tong[p]["F_min"] >= SAN_FP]
    for p in THU_TU:
        tong[p]["loai_o_buoc"] = 1 if p not in con else None
    if not con:
        chon_ = "TFIDF"
        ghi = "không phương pháp nào qua mức sàn"
    else:
        smin = min(tong[p]["S"] for p in con)
        con2 = [p for p in con if abs(tong[p]["S"] - smin) < 1e-9]
        for p in con:
            if p not in con2:
                tong[p]["loai_o_buoc"] = 2
        fmax = max(tong[p]["F"] for p in con2)
        hoa = [p for p in con2 if fmax - tong[p]["F"] < 0.05]
        chon_ = hoa[0]    # THU_TU theo số #, nên phần tử đầu có số # nhỏ nhất
        for p in con2:
            if p != chon_:
                tong[p]["loai_o_buoc"] = 3
        ghi = (f"qua mức sàn: {', '.join(con)}; S nhỏ nhất = {smin:.2f}: {', '.join(con2)}; "
               f"F cao nhất: {chon_} ({tong[chon_]['F']:.2f}%)" + (f"; hoà (< 0,05 điểm) với {', '.join(hoa[1:])}, chọn số # nhỏ hơn" if len(hoa) > 1 else ""))
    kq = {"tap": tens, "bang": bang, "tong": tong, "duoc_chon": chon_, "ghi": ghi, "du_kien": a.du_kien}
    (out / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"# {a.tieu_de}", "", f"Tập chọn: {', '.join(tens)}. Ô: TP sót (một seed: từng seed) / giảm FP % (một seed: TB 3 seed).", "",
         "| # | Phương pháp | " + " | ".join(tens) + " | **S** | **F** | **F_min** (tập) | Bị loại ở bước |", "|---" * (len(tens) + 6) + "|"]
    for p in THU_TU:
        t = tong[p]
        o = [f"{'/'.join(map(str, bang[x][p]['TP_sot']))} / {bang[x][p]['giam_FP_TB']:.1f}" for x in tens]
        nm = f"**{p}** ⟵ chọn" if p == chon_ else p
        lo = {1: "1 (F_min < 80%)", 2: "2 (S lớn hơn)", 3: "3 (F thấp hơn)", None: "—"}[t["loai_o_buoc"]]
        L.append(f"| {t['so']} | {nm} | " + " | ".join(o) + f" | {t['S']:.2f} | {t['F']:.2f} | {t['F_min']:.1f} ({t['tap_F_min']}) | {lo} |")
    L += ["", f"**Kết quả luật vòng 2:** {ghi}.", "", f"**Phương pháp được chọn: `{chon_}`.**"]
    if a.du_kien:
        L.append("")
        L.append(f"Dự kiến ở mục 5 của quy trình: `{a.du_kien}` → " + ("**khớp**." if a.du_kien == chon_ else "**khác**; dùng phương pháp tính ra (xem lý do chênh)."))
    (out / "BANG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.hinh:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150)
        for p in THU_TU:
            x, y = tong[p]["F_min"], tong[p]["S"]
            c = "#7f7f7f" if p == "TFIDF" else ("#d62728" if p.startswith("HOAC") else ("#1f77b4" if p in MOT_SEED else "#2ca02c"))
            ax.scatter(x, y, s=150 if p == chon_ else 45, c=c, marker="*" if p == chon_ else "o",
                       edgecolors="k" if p == chon_ else "none", zorder=3)
            # HOẶC ghi dưới điểm, còn lại ghi trên, để các điểm trùng / sát nhau không chồng chữ
            ax.annotate(f"#{tong[p]['so']}", (x, y), textcoords="offset points",
                        xytext=(5, -11) if p.startswith("HOAC") else ((-20, 4) if p in MOT_SEED else (5, 4)), fontsize=8,
                        fontweight="bold" if p == chon_ else "normal")
        chu = "\n".join(f"#{tong[p]['so']} {p}" + ("  ⟵ chọn" if p == chon_ else "") +
                         f"   (S {tong[p]['S']:.1f}; F_min {tong[p]['F_min']:.1f})" for p in THU_TU)
        ax.text(1.02, 0.5, chu, transform=ax.transAxes, fontsize=7, va="center", ha="left", family="DejaVu Sans")
        ax.axvline(SAN_FP, color="k", ls="--", lw=1)
        ax.text(SAN_FP - 1, ax.get_ylim()[1] * 0.97, "mức sàn 80%", ha="right", va="top", fontsize=8)
        ax.set_xlabel("F_min: giảm FP nhỏ nhất qua 7 tập chọn (%)")
        ax.set_ylabel("S: tổng TP sót trên 7 tập chọn\n(DL, DL+TFIDF: TB 3 seed)")
        ax.set_title(a.tieu_de, fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        Path(a.hinh).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.hinh)
        print(f"[i] hình: {a.hinh}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="lenh", required=True)
    c = sub.add_parser("cham")
    c.add_argument("--bench", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--lam-lai", action="store_true")
    c.add_argument("--giu-kin-k4", action="store_true", help="cho phép chấm tập giữ kín (chỉ ở K4)")
    c.add_argument("--giu-kin-vong2", action="store_true", help="cho phép chấm tập giữ kín vòng 2 vong2_… (chỉ ở V4)")
    t = sub.add_parser("tinh")
    t.add_argument("--nhom", action="append", required=True, help='"tên=run_s2026,run_s1,run_s2" (3 seed của ensemble)')
    t.add_argument("--them", action="append", help='"tên=run_s3,run_s4": seed thêm, chỉ báo cáo thêm')
    t.add_argument("--out", required=True)
    t.add_argument("--tieu-de", default="K2: ensemble, lưới an toàn, lề ngưỡng")
    t.add_argument("--hinh", default=None)
    t.add_argument("--boot-pp", default=None, help="phương pháp cần KTC bootstrap so với TFIDF (K4)")
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--seed", type=int, default=12345)
    t.add_argument("--da-dang-ky", default=None,
                   help="(K4) phương pháp đã đăng ký trước; đánh dấu nó thay cho kết quả luật áp trên chính tập này")
    c2 = sub.add_parser("chon2", help="(V2) luật chọn vòng 2 có mức sàn F_min >= 80%%")
    c2.add_argument("--nhom", action="append", required=True)
    c2.add_argument("--out", required=True)
    c2.add_argument("--tieu-de", default="V2: luật chọn vòng 2")
    c2.add_argument("--hinh", default=None)
    c2.add_argument("--du-kien", default=None, help="phương pháp dự kiến ở mục 5 của quy trình (chỉ để đối chiếu)")
    a = ap.parse_args()
    {"cham": cham, "tinh": tinh, "chon2": chon2}[a.lenh](a)


if __name__ == "__main__":
    main()
