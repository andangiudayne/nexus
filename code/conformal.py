# -*- coding: utf-8 -*-
"""
(V1, V5) Kiểm chứng lý thuyết conformal về số TP sót khi ngưỡng = điểm TP val thấp nhất (VONG2_11_12.md, phần 2).

Gọi n = số TP val, m = số TP test, K = số TP test có điểm < TP val thấp nhất. Nếu điểm TP val và TP test hoán đổi được:
    P(K >= k) = prod_{i=0}^{k-1} (m - i) / (n + m - i),   P(K = 0) = n / (n + m),   E[K] = m / (n + 1).

Script này KHÔNG chấm điểm model; chỉ đọc điểm đã lưu ở runs/k2_diem/<run>/diem_{val,test}.csv (ket_hop_nang_cao.py cham)
và trường `group` của benchmark (val/test của các tập chọn). Các bước:
  0) kiểm tra công thức bằng mô phỏng thứ hạng thuần (không dùng dữ liệu): E[K], P(K=0), P(K>=2);
  1) mỗi tập, mỗi phương pháp ngưỡng "TP val thấp nhất" (TFIDF, DL, DL+TFIDF, DL_ens, DL_ens+TFIDF): K đo được so với
     E[K] công thức; đối chiếu K với bảng K2/K3/K4 (ket_qua.json) để chắc cách tính khớp;
  2) hoán vị (a) theo từng TP và (b) theo nhóm nguồn (khoá = phần trước '|' của `group`), 2.000 lần;
  3) ngưỡng theo recall mục tiêu có bảo đảm (99%, 98%; P(recall test >= mục tiêu) >= 0,9): chọn k = số TP val được phép
     nằm dưới ngưỡng bằng mô phỏng thứ hạng (đối chiếu với phân phối chính xác), báo giảm FP test (chỉ mô tả);
  4) hình docs/hinh/conformal.png.

  .venv\\Scripts\\python.exe -X utf8 code\\conformal.py --out runs\\v1_conformal --hinh docs\\hinh\\conformal.png
  (V5)  ... --vong2  : thêm chia7–9 (chỉ sau V4)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
DIEM = ROOT / "runs" / "k2_diem"
PROC = ROOT / "data" / "processed"
EPS = 1e-6
SEEDS = ("s2026", "s1", "s2")
PP = ["TFIDF", "DL", "DL+TFIDF", "DL_ens", "DL_ens+TFIDF"]   # các phương pháp ngưỡng "TP val thấp nhất"
MOT_SEED = {"DL", "DL+TFIDF"}


def tap_chon(nhan, vong2=False):
    """(tên tập, benchmark, [run 3 seed], vai trò). vai trò: 'chon' (7 tập chọn) hoặc 'vong2' (chia7–9)."""
    if nhan == "v4":
        L = [("cu", "pub_v4_cs2_n12000", "n2_v4_cs2")] + \
            [(f"chia{k}", f"h1_v4_chia{k}", f"h1_v4_chia{k}") for k in (1, 2, 3)] + \
            [(f"chia{k}", f"k1_v4_chia{k}", f"k4_v4_chia{k}") for k in (4, 5, 6)]
    else:
        L = [("cu", "k3_v5_cu", "k3_v5_cu")] + \
            [(f"chia{k}", f"k3_v5_chia{k}", f"k3_v5_chia{k}") for k in (1, 2, 3)] + \
            [(f"chia{k}", f"k1_v5_chia{k}", f"k4_v5_chia{k}") for k in (4, 5, 6)]
    out = [(t, b, [f"{r}_{s}" for s in SEEDS], "chon") for t, b, r in L]
    if vong2:
        out += [(f"chia{k}", f"vong2_{nhan}_chia{k}", [f"vong2_{nhan}_chia{k}_{s}" for s in SEEDS], "vong2")
                for k in (7, 8, 9)]
    return out


def doc(run, sp):
    with open(DIEM / run / f"diem_{sp}.csv", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["id"])
    return ([r["id"] for r in rows], np.array([int(r["nhan"]) for r in rows]),
            np.array([float(r["dl"]) for r in rows]), np.array([float(r["tfidf"]) for r in rows]))


def nhom_cua(bench, sp):
    """id -> khoá nhóm nguồn (phần trước '|' của group). Chỉ đọc id và group."""
    d = {}
    with open(PROC / bench / f"{sp}.jsonl", encoding="utf-8") as f:
        for x in f:
            if x.strip():
                r = json.loads(x)
                d[r["id"]] = r["group"].split("|")[0]
    return d


def diem_tap(bench, runs):
    """Trả về yv, yt, nhóm val/test (mảng), FP test mask, và {pp: [(sv, st) theo đơn vị]}."""
    V = [doc(r, "val") for r in runs]
    T = [doc(r, "test") for r in runs]
    for v, t in zip(V[1:], T[1:]):
        assert v[0] == V[0][0] and t[0] == T[0][0]
    yv, yt = V[0][1], T[0][1]
    tfv, tft = V[0][3], T[0][3]
    ev = np.mean([v[2] for v in V], axis=0)
    et = np.mean([t[2] for t in T], axis=0)
    s = {"TFIDF": [(tfv, tft)],
         "DL": [(v[2], t[2]) for v, t in zip(V, T)],
         "DL+TFIDF": [((v[2] + tfv) / 2, (t[2] + tft) / 2) for v, t in zip(V, T)],
         "DL_ens": [(ev, et)],
         "DL_ens+TFIDF": [((ev + tfv) / 2, (et + tft) / 2)]}
    gv, gt = nhom_cua(bench, "val"), nhom_cua(bench, "test")
    return yv, yt, np.array([gv[i] for i in V[0][0]]), np.array([gt[i] for i in T[0][0]]), T[0][0], s


def dem_sot(sv, yv, st, yt):
    return int((st[yt == 1] < np.min(sv[yv == 1]) - EPS).sum())


# ------------------------------------------------------------------ công thức
def ek(n, m):
    return m / (n + 1)


def p0(n, m):
    return n / (n + m)


def p_ge(n, m, k):
    return float(np.prod([(m - i) / (n + m - i) for i in range(k)])) if k <= m else 0.0


def pmf_kk(n, m, k):
    """Phân phối chính xác của K_k = số TP test nằm dưới TP val thấp thứ (k+1) (k = 0 là K ở trên).
    P(K_k = j) = C(j+k, k) C(m-j+n-k-1, n-k-1) / C(n+m, n)."""
    tot = math.comb(n + m, n)
    return np.array([math.comb(j + k, k) * math.comb(m - j + n - k - 1, n - k - 1) / tot for j in range(m + 1)])


def mo_phong_hang(n, m, k, reps, rng):
    """Mô phỏng thứ hạng thuần: xếp ngẫu nhiên n nhãn 'val' và m nhãn 'test', K_k = số test trước val thứ k+1."""
    out = np.empty(reps, dtype=int)
    base = np.r_[np.ones(n, bool), np.zeros(m, bool)]
    for r in range(reps):
        o = base[rng.permutation(n + m)]
        pos = np.flatnonzero(o)[k]           # vị trí val thứ k+1 (đã sắp theo điểm tăng dần)
        out[r] = pos - k                      # số test đứng trước nó
    return out


def kiem_tra_cong_thuc(rng):
    """Bước 0: công thức đúng cho chính nó (không phụ thuộc dữ liệu)."""
    L = []
    for n, m in ((5, 3), (40, 60), (250, 280)):
        K = mo_phong_hang(n, m, 0, 100000 if n < 100 else 20000, rng)
        pm = pmf_kk(n, m, 0)
        L.append({"n": n, "m": m, "EK_cong_thuc": ek(n, m), "EK_mo_phong": float(K.mean()),
                  "EK_tu_pmf": float((np.arange(m + 1) * pm).sum()),
                  "P0_cong_thuc": p0(n, m), "P0_mo_phong": float((K == 0).mean()),
                  "P_ge2_cong_thuc": p_ge(n, m, 2), "P_ge2_mo_phong": float((K >= 2).mean()),
                  "P_ge2_tu_pmf": float(pm[2:].sum()), "tong_pmf": float(pm.sum()), "so_lan": int(len(K))})
    return L


def auc_vt(sv_tp, st_tp):
    """P(điểm TP val > điểm TP test) (+0,5 nếu bằng). Hoán đổi được thì ≈ 0,5; > 0,5 nghĩa là val lạc quan hơn test."""
    a = np.sort(st_tp)
    lt = np.searchsorted(a, sv_tp, side="left")
    le = np.searchsorted(a, sv_tp, side="right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(sv_tp) * len(st_tp)))


def la_batfish_test(g):
    return g.startswith("cfg:batfish_configs/projects/") and "/src/test/resources/" in g


def p_tong(pmfs, obs):
    """P(tổng K >= obs) khi K các tập độc lập, mỗi K theo phân phối chính xác (tích chập)."""
    d = np.array([1.0])
    for p in pmfs:
        d = np.convolve(d, p)
    return float(d[int(math.ceil(obs - 1e-9)):].sum())


def p_so_tap_0(p0s, obs):
    """P(số tập 0 sót <= obs), mỗi tập độc lập Bernoulli(P0) (Poisson-nhị thức)."""
    d = np.array([1.0])
    for p in p0s:
        d = np.convolve(d, [1 - p, p])
    return float(d[:obs + 1].sum())


# ------------------------------------------------------------------ hoán vị
def hoan_vi_tp(sv_tp, st_tp, reps, rng):
    """(a) gộp điểm TP val + TP test, chia lại ngẫu nhiên đúng kích thước n, m."""
    n, m = len(sv_tp), len(st_tp)
    z = np.r_[sv_tp, st_tp]
    K = np.empty(reps)
    for r in range(reps):
        p = rng.permutation(n + m)
        K[r] = (z[p[n:]] < z[p[:n]].min() - EPS).sum()
    return K


def hoan_vi_nhom(diem_nhom, g_val, reps, rng):
    """(b) diem_nhom: list mảng điểm TP của từng nhóm (nhóm có TP ở val hoặc test). Chọn ngẫu nhiên g_val nhóm làm val."""
    G = len(diem_nhom)
    K, D, Z = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        p = rng.permutation(G)
        v = np.concatenate([diem_nhom[i] for i in p[:g_val]])
        t = np.concatenate([diem_nhom[i] for i in p[g_val:]]) if G > g_val else np.array([])
        K[r] = (t < v.min() - EPS).sum()
        D[r] = ek(len(v), len(t))
        Z[r] = p0(len(v), len(t))
    return K, D, Z


# ------------------------------------------------------------------ ngưỡng recall có bảo đảm
def chon_k(n, m, muc_tieu, tin_cay, rng, reps):
    """k lớn nhất sao cho P(số TP test sót <= floor((1-muc_tieu)*m)) >= tin_cay; mô phỏng + phân phối chính xác."""
    a = int(math.floor((1 - muc_tieu) * m + 1e-9))
    best, P_best, P_exact_best = 0, None, None
    for k in range(0, n):
        pe = float(pmf_kk(n, m, k)[:a + 1].sum())
        if pe < tin_cay - 0.02:      # xa dưới mức: dừng (phân phối K_k tăng dần theo k)
            break
        ps = float((mo_phong_hang(n, m, k, reps, rng) <= a).mean())
        if ps >= tin_cay:
            best, P_best, P_exact_best = k, ps, pe
        else:
            break
    if P_best is None:   # k = 0 cũng không đạt (chỉ xảy ra khi a = 0 và n/(n+m) < tin_cay)
        P_best = float((mo_phong_hang(n, m, 0, reps, rng) <= a).mean())
        P_exact_best = float(pmf_kk(n, m, 0)[:a + 1].sum())
    return best, a, P_best, P_exact_best


def do_nguong(sv, yv, st, yt, k):
    t = float(np.sort(sv[yv == 1])[k] - EPS)
    giu = st >= t
    N = int((yt == 0).sum())
    return {"TP_sot": int((~giu & (yt == 1)).sum()), "recall": float((giu & (yt == 1)).sum() / (yt == 1).sum()),
            "giam_FP": 100 * (1 - int((giu & (yt == 0)).sum()) / N), "nguong": t}


# ------------------------------------------------------------------ chính
def doi_chieu_bang(nhan, ten, vai, pp, K_do):
    """Đối chiếu K đo được với bảng của ket_hop_nang_cao.py tinh (K2/K3/K4) cho cùng tập."""
    if vai != "chon":
        return None
    if ten in ("chia4", "chia5", "chia6"):
        p = ROOT / "runs" / f"k4_bang_{nhan}" / "ket_qua.json"
    else:
        p = ROOT / "runs" / ("k2_bang_v4" if nhan == "v4" else "k3_bang_v5") / "ket_qua.json"
    if not p.exists():
        return None
    b = json.loads(p.read_text(encoding="utf-8"))["bang"]
    if ten not in b:
        return None
    return b[ten]["pp"][pp]["TP_sot"] == K_do


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hinh", default=None)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--reps-k", type=int, default=4000, help="số lần mô phỏng khi chọn k (bước 3)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--vong2", action="store_true", help="thêm chia7–9 (chỉ dùng sau V4)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    kq = {"kiem_tra_cong_thuc": kiem_tra_cong_thuc(rng), "tap": {}, "recall_bao_dam": {}}
    for nhan in ("v4", "v5"):
        kq["tap"][nhan], kq["recall_bao_dam"][nhan] = [], []
        for ten, bench, runs, vai in tap_chon(nhan, a.vong2):
            yv, yt, gv, gt, ids_t, S = diem_tap(bench, runs)
            n, m = int(yv.sum()), int(yt.sum())
            labd_test = int(sum(("/LabD/" in g) for g, y in zip(gt, yt) if y == 1))
            labd_val = int(sum(("/LabD/" in g) for g, y in zip(gv, yv) if y == 1))
            g_val_tp = sorted({g for g, y in zip(gv, yv) if y == 1})
            g_test_tp = sorted({g for g, y in zip(gt, yt) if y == 1})
            assert not set(g_val_tp) & set(g_test_tp)
            for pp in PP:
                Kd, Ka, Kb, Db, Zb, Za, labd_sot, bf_sot, AU = [], [], [], [], [], [], 0, 0, []
                for sv, st in S[pp]:
                    Kd.append(dem_sot(sv, yv, st, yt))
                    sot = (st < np.min(sv[yv == 1]) - EPS) & (yt == 1)
                    labd_sot += int(sum("/LabD/" in g for g in gt[sot]))
                    bf_sot += int(sum(la_batfish_test(g) for g in gt[sot]))
                    AU.append(auc_vt(sv[yv == 1], st[yt == 1]))
                    ka = hoan_vi_tp(sv[yv == 1], st[yt == 1], a.reps, rng)
                    dn = [sv[(gv == g) & (yv == 1)] for g in g_val_tp] + [st[(gt == g) & (yt == 1)] for g in g_test_tp]
                    kb, db, zb = hoan_vi_nhom(dn, len(g_val_tp), a.reps, rng)
                    Ka.append(ka); Kb.append(kb); Db.append(db); Zb.append(zb)
                kq["tap"][nhan].append({
                    "tap": ten, "vai": vai, "bench": bench, "pp": pp, "n": n, "m": m,
                    "so_nhom_TP_val": len(g_val_tp), "so_nhom_TP_test": len(g_test_tp),
                    "LabD_TP_val": labd_val, "LabD_TP_test": labd_test,
                    "EK_cong_thuc": ek(n, m), "P0_cong_thuc": p0(n, m),
                    "EK_hv_a": float(np.mean([x.mean() for x in Ka])), "P0_hv_a": float(np.mean([(x == 0).mean() for x in Ka])),
                    "EK_hv_b": float(np.mean([x.mean() for x in Kb])), "P0_hv_b": float(np.mean([(x == 0).mean() for x in Kb])),
                    "EK_cong_thuc_hv_b": float(np.mean([x.mean() for x in Db])),
                    "P0_cong_thuc_hv_b": float(np.mean([x.mean() for x in Zb])),
                    "K_do": Kd, "K_do_TB": float(np.mean(Kd)), "so_don_vi_0_sot": int(sum(k == 0 for k in Kd)),
                    "so_don_vi": len(Kd), "LabD_sot_luot": labd_sot, "batfish_test_sot_luot": bf_sot,
                    "batfish_test_TP_test": int(sum(la_batfish_test(g) for g, y in zip(gt, yt) if y == 1)),
                    "AUC_val_test_TP": AU, "AUC_val_test_TP_TB": float(np.mean(AU)),
                    "_Kb": [x.tolist() for x in Kb],
                    "khop_bang_K": doi_chieu_bang(nhan, ten, vai, pp, Kd)})
            # bước 3: recall có bảo đảm (mô tả)
            for muc in (0.99, 0.98):
                k, amax, P, Pe = chon_k(n, m, muc, 0.9, rng, a.reps_k)
                r = {"tap": ten, "vai": vai, "muc_tieu": muc, "n": n, "m": m, "k": k, "duoc_sot_toi_da": amax,
                     "P_dat_mo_phong": P, "P_dat_chinh_xac": Pe, "pp": {}}
                for pp in ("TFIDF", "DL_ens", "DL_ens+TFIDF"):
                    sv, st = S[pp][0]
                    r["pp"][pp] = {"bao_dam": do_nguong(sv, yv, st, yt, k), "recall100": do_nguong(sv, yv, st, yt, 0)}
                kq["recall_bao_dam"][nhan].append(r)
            print(f"[i] {nhan} {ten}: n={n} m={m}", flush=True)
        kq.setdefault("kiem_dinh", {})[nhan] = kiem_dinh(kq["tap"][nhan], rng)
        for r in kq["tap"][nhan]:
            r.pop("_Kb")
    (out / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    viet_bang(kq, out / "BANG.md")
    if a.hinh:
        ve(kq, a.hinh)


def cac_vai(rows):
    """Nhóm để cộng tổng: 'chon' (7 tập chọn), 'vong2' (chia7–9) và 'tat_ca' (10 tập) nếu có cả hai."""
    v = sorted({r["vai"] for r in rows})
    return v + (["tat_ca"] if len(v) > 1 else [])


def loc_vai(rows, vai):
    return [r for r in rows if vai == "tat_ca" or r["vai"] == vai]


TEN_VAI = {"chon": "7 tập chọn", "vong2": "chia7–9", "tat_ca": "cả 10 tập"}


def kiem_dinh(rows, rng):
    """Tổng K của mỗi phương pháp qua các tập (theo vai trò): p một phía P(ΣK >= đo) theo công thức chính xác và theo
    hoán vị nhóm (b) (cộng các lần hoán vị độc lập giữa các tập); P(số tập 0 sót <= đo). Phương pháp một seed: tính
    cho tổng của từng seed. Giả định các tập độc lập (thực tế không hẳn: các cách chia dùng chung nguồn)."""
    out = {}
    for vai in cac_vai(rows):
        for pp in PP:
            rr = [r for r in loc_vai(rows, vai) if r["pp"] == pp]
            pm = [pmf_kk(r["n"], r["m"], 0) for r in rr]
            p0s = [r["P0_cong_thuc"] for r in rr]
            res = []
            for u in range(rr[0]["so_don_vi"]):
                obs = sum(r["K_do"][u] for r in rr)
                z = sum(r["K_do"][u] == 0 for r in rr)
                sb = np.zeros(len(rr[0]["_Kb"][u]))
                for r in rr:
                    sb += rng.permutation(np.array(r["_Kb"][u]))
                res.append({"tong_K": obs, "p_cong_thuc": p_tong(pm, obs), "p_hv_b": float((sb >= obs - 1e-9).mean()),
                            "so_tap_0": int(z), "p_so_tap_0": p_so_tap_0(p0s, z),
                            "hv_b_TB": float(sb.mean()), "hv_b_p95": float(np.percentile(sb, 95))})
            out[f"{vai}|{pp}"] = res
    return out


def viet_bang(kq, path):
    L = ["# V1: kiểm chứng lý thuyết conformal (ngưỡng = điểm TP val thấp nhất)", "",
         "## 0. Kiểm tra công thức bằng mô phỏng thứ hạng (không dùng dữ liệu)", "",
         "| n | m | E[K] công thức | E[K] mô phỏng | E[K] từ phân phối | P(K=0) công thức | P(K=0) mô phỏng | "
         "P(K≥2) công thức | P(K≥2) mô phỏng | số lần |", "|---" * 10 + "|"]
    for r in kq["kiem_tra_cong_thuc"]:
        L.append(f"| {r['n']} | {r['m']} | {r['EK_cong_thuc']:.4f} | {r['EK_mo_phong']:.4f} | {r['EK_tu_pmf']:.4f} | "
                 f"{r['P0_cong_thuc']:.4f} | {r['P0_mo_phong']:.4f} | {r['P_ge2_cong_thuc']:.4f} | {r['P_ge2_mo_phong']:.4f} | "
                 f"{r['so_lan']} |")
    for nhan, rows in kq["tap"].items():
        L += ["", f"## Nhãn {nhan}: K đo được so với lý thuyết", "",
              "E[K] (a) = hoán vị theo từng TP (kiểm tra cài đặt, phải ≈ công thức). E[K] (b) = hoán vị theo nhóm nguồn "
              "(giữ số nhóm có TP của val; n, m đổi theo lần), kèm trung bình m/(n+1) của chính các lần đó. "
              "Phương pháp một seed: K đo được ghi từng seed 2026/1/2, các cột khác là TB 3 seed.", "",
              "| Tập | Phương pháp | n | m | nhóm TP val/test | E[K] công thức | E[K] (a) | E[K] (b) | m/(n+1) TB ở (b) | "
              "P(K=0) công thức | P(K=0) (b) | **K đo được** | khớp bảng K | AUC TP val>test | TP batfish-test: sót / trong test |",
              "|---" * 15 + "|"]
        for r in rows:
            L.append(f"| {r['tap']} | {r['pp']} | {r['n']} | {r['m']} | {r['so_nhom_TP_val']}/{r['so_nhom_TP_test']} | "
                     f"{r['EK_cong_thuc']:.2f} | {r['EK_hv_a']:.2f} | {r['EK_hv_b']:.2f} | {r['EK_cong_thuc_hv_b']:.2f} | "
                     f"{r['P0_cong_thuc']:.2f} | {r['P0_hv_b']:.2f} | **{'/'.join(map(str, r['K_do']))}** | "
                     f"{'—' if r['khop_bang_K'] is None else ('ok' if r['khop_bang_K'] else '!!')} | "
                     f"{r['AUC_val_test_TP_TB']:.3f} | {r['batfish_test_sot_luot']} / {r['batfish_test_TP_test']} |")
        for vai in cac_vai(rows):
            L += ["", f"**Tổng theo phương pháp ({TEN_VAI[vai]}):**", "",
                  "| Phương pháp | Σ E[K] công thức | Σ E[K] (a) | Σ E[K] (b) | **Σ K đo được** (TB seed) | Đo / công thức | "
                  "Σ P(K=0) công thức (số tập 0 sót kỳ vọng) | Σ P(K=0) (b) | **Số đơn vị 0 sót** | TP LabD bị sót (lượt) | "
                  "TP batfish-test bị sót (lượt) | AUC TP val>test (TB) |",
                  "|---" * 12 + "|"]
            for pp in PP:
                rr = [r for r in loc_vai(rows, vai) if r["pp"] == pp]
                se, sa, sb = (sum(r[k] for r in rr) for k in ("EK_cong_thuc", "EK_hv_a", "EK_hv_b"))
                sk = sum(r["K_do_TB"] for r in rr)
                s0 = sum(r["P0_cong_thuc"] for r in rr)
                s0b = sum(r["P0_hv_b"] for r in rr)
                d0 = sum(r["so_don_vi_0_sot"] for r in rr)
                dv = sum(r["so_don_vi"] for r in rr)
                ld = sum(r["LabD_sot_luot"] for r in rr)
                L.append(f"| {pp} | {se:.2f} | {sa:.2f} | {sb:.2f} | **{sk:.2f}** | {sk / se:.2f} | {s0:.2f} / {len(rr)} | "
                         f"{s0b:.2f} / {len(rr)} | **{d0}/{dv}**" + (f" (≈ {d0 / dv * len(rr):.2f} / {len(rr)} tập)" if dv > len(rr) else "")
                         + f" | {ld} | {sum(r['batfish_test_sot_luot'] for r in rr)} / {sum(r['K_do_TB'] * r['so_don_vi'] for r in rr):.0f} | "
                         f"{np.mean([r['AUC_val_test_TP_TB'] for r in rr]):.3f} |")
            kd = kq["kiem_dinh"][nhan]
            L += ["", "*Kiểm định một phía (giả định các tập độc lập; thực tế các cách chia dùng chung nguồn nên chỉ là xấp xỉ).* "
                  "p(công thức) = P(ΣK ≥ đo) theo phân phối chính xác; p(b) = như vậy theo hoán vị nhóm; "
                  "p(số tập 0) = P(số tập 0 sót ≤ đo). Phương pháp một seed: mỗi seed một dòng.", "",
                  "| Phương pháp | seed | ΣK đo | p(công thức) | ΣK TB ở (b) / p95 | p(b) | số tập 0 sót | p(số tập 0) |",
                  "|---" * 8 + "|"]
            for pp in PP:
                for u, x in enumerate(kd[f"{vai}|{pp}"]):
                    sd = SEEDS[u][1:] if pp in MOT_SEED else "—"
                    L.append(f"| {pp} | {sd} | {x['tong_K']} | {x['p_cong_thuc']:.3f} | {x['hv_b_TB']:.2f} / {x['hv_b_p95']:.0f} | "
                             f"{x['p_hv_b']:.3f} | {x['so_tap_0']} | {x['p_so_tap_0']:.3f} |")
    for nhan, rows in kq["recall_bao_dam"].items():
        L += ["", f"## Nhãn {nhan}: ngưỡng theo recall mục tiêu có bảo đảm (mô tả, không dùng để chọn)", "",
              "k = số TP val được phép nằm dưới ngưỡng (ngưỡng = TP val thấp thứ k+1), chọn lớn nhất sao cho "
              "P(số TP test sót ≤ ⌊(1−mục tiêu)·m⌋) ≥ 0,9 theo mô phỏng thứ hạng (4.000 lần; cột 'chính xác' là phân phối "
              "đúng để đối chiếu). Ô: TP sót / giảm FP % ở ngưỡng có bảo đảm (trong ngoặc: ở ngưỡng recall 100%). "
              "⚠ = ngay cả k = 0 (ngưỡng recall 100% trên val) cũng không đạt mức 0,9: với n, m này mục tiêu đó không bảo đảm được.", "",
              "| Tập | Mục tiêu | n | m | được sót tối đa | k | P(đạt) mô phỏng / chính xác | TFIDF | DL_ens | DL_ens+TFIDF |",
              "|---" * 10 + "|"]
        for r in rows:
            o = [f"{r['pp'][p]['bao_dam']['TP_sot']} / {r['pp'][p]['bao_dam']['giam_FP']:.1f} "
                 f"({r['pp'][p]['recall100']['TP_sot']} / {r['pp'][p]['recall100']['giam_FP']:.1f})"
                 for p in ("TFIDF", "DL_ens", "DL_ens+TFIDF")]
            L.append(f"| {r['tap']} | {r['muc_tieu']:.0%} | {r['n']} | {r['m']} | {r['duoc_sot_toi_da']} | {r['k']} | "
                     f"{r['P_dat_mo_phong']:.3f} / {r['P_dat_chinh_xac']:.3f}{' ⚠' if r['P_dat_chinh_xac'] < 0.9 else ''} | "
                     + " | ".join(o) + " |")
        for vai in cac_vai(rows):
            for muc in (0.99, 0.98):
                rr = [r for r in loc_vai(rows, vai) if r["muc_tieu"] == muc]
                o = []
                for p in ("TFIDF", "DL_ens", "DL_ens+TFIDF"):
                    o.append(f"{p}: sót {sum(r['pp'][p]['bao_dam']['TP_sot'] for r in rr)} / "
                             f"{sum(r['m'] for r in rr)} TP, giảm FP TB {np.mean([r['pp'][p]['bao_dam']['giam_FP'] for r in rr]):.1f}% "
                             f"(recall 100%: sót {sum(r['pp'][p]['recall100']['TP_sot'] for r in rr)}, "
                             f"{np.mean([r['pp'][p]['recall100']['giam_FP'] for r in rr]):.1f}%); "
                             f"số tập đạt mục tiêu {sum(r['pp'][p]['bao_dam']['recall'] >= muc - 1e-12 for r in rr)}/{len(rr)}")
                L.append(f"\n**Tổng {TEN_VAI[vai]}, mục tiêu {muc:.0%}:** " + "; ".join(o) + ".")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def ve(kq, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mau = {"TFIDF": "#7f7f7f", "DL": "#1f77b4", "DL+TFIDF": "#17becf", "DL_ens": "#2ca02c", "DL_ens+TFIDF": "#d62728"}
    dau = {"v4": "o", "v5": "s"}
    rng = np.random.default_rng(0)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150, gridspec_kw={"width_ratios": [1, 1, 1.05]})
    # (a) từng tập × phương pháp
    for nhan, rows in kq["tap"].items():
        for r in rows:
            a1.scatter(r["EK_cong_thuc"] + rng.uniform(-0.012, 0.012), r["K_do_TB"] + rng.uniform(-0.06, 0.06),
                       c=mau[r["pp"]], marker=dau[nhan], s=24, alpha=0.75, edgecolors="k" if r["vai"] == "vong2" else "none",
                       linewidths=0.6)
    xx = np.linspace(0.8, 1.25, 10)
    a1.plot(xx, xx, "k--", lw=1)
    a1.set_xlim(0.8, 1.25)
    a1.set_xlabel("E[K] = m/(n+1) dự đoán"); a1.set_ylabel("TP sót đo được (DL, DL+TFIDF: TB 3 seed)")
    a1.set_title("(a) Từng tập × phương pháp (điểm rung nhẹ)\nđường đứt: y = x", fontsize=9)
    a1.grid(alpha=0.3)
    # (b) P(0 sót) theo n/m
    x = np.linspace(0.3, 2.5, 100)
    a2.plot(x, x / (1 + x), "k-", lw=1.2, label="lý thuyết n/(n+m)")
    for pp, c in mau.items():
        rr = [r for n_ in kq["tap"] for r in kq["tap"][n_] if r["pp"] == pp]
        for r in rr:
            a2.scatter(r["n"] / r["m"], r["so_don_vi_0_sot"] / r["so_don_vi"] + rng.uniform(-0.015, 0.015), c=c,
                       marker=dau[next(n_ for n_ in kq["tap"] if r in kq["tap"][n_])], s=14, alpha=0.45,
                       edgecolors="k" if r["vai"] == "vong2" else "none", linewidths=0.5)
        xm = np.mean([r["n"] / r["m"] for r in rr])
        ym = sum(r["so_don_vi_0_sot"] for r in rr) / sum(r["so_don_vi"] for r in rr)
        a2.scatter(xm, ym, c=c, marker="*", s=200, edgecolors="k", zorder=4)
    a2.set_xlim(0.3, 2.5); a2.set_ylim(-0.05, 1.05)
    a2.set_xlabel("n / m (số TP val / số TP test)"); a2.set_ylabel("Tỉ lệ tập (hoặc run) có 0 TP sót")
    a2.set_title("(b) P(0 sót): đường lý thuyết; chấm nhỏ = từng tập,\nsao = tần suất gộp của mỗi phương pháp (v4+v5)", fontsize=9)
    a2.grid(alpha=0.3)
    # (c) tổng theo phương pháp, kèm khoảng 90% của ΣK theo phân phối chính xác (giả định độc lập)
    pos = 0
    tick, lab = [], []
    for nhan in kq["tap"]:
        for vai in sorted({r["vai"] for r in kq["tap"][nhan]}):
            for pp in PP:
                rr = [r for r in kq["tap"][nhan] if r["pp"] == pp and r["vai"] == vai]
                d = np.array([1.0])
                for r in rr:
                    d = np.convolve(d, pmf_kk(r["n"], r["m"], 0))
                cdf = np.cumsum(d)
                lo, hi = int(np.searchsorted(cdf, 0.05)), int(np.searchsorted(cdf, 0.95))
                se = sum(r["EK_cong_thuc"] for r in rr)
                sk = sum(r["K_do_TB"] for r in rr)
                a3.plot([pos, pos], [lo, hi], color="#bbbbbb", lw=6, solid_capstyle="butt", zorder=1)
                a3.scatter(pos, se, marker="_", c="k", s=160, zorder=2)
                a3.scatter(pos, sk, c=mau[pp], marker=dau[nhan], s=55, edgecolors="k" if vai == "vong2" else "none", zorder=3)
                tick.append(pos); lab.append(f"{pp} {nhan}" + (" (7–9)" if vai == "vong2" else ""))
                pos += 1
            pos += 0.7
    a3.set_xticks(tick); a3.set_xticklabels(lab, rotation=60, ha="right", fontsize=6.5)
    a3.set_ylabel("Tổng TP sót qua các tập (DL, DL+TFIDF: TB 3 seed)")
    a3.set_title("(c) Tổng theo phương pháp: gạch đen = Σ E[K],\nthanh xám = khoảng 90% lý thuyết, chấm = đo được", fontsize=9)
    a3.set_ylim(bottom=0)
    a3.grid(alpha=0.3, axis="y")
    hs = [a1.scatter([], [], c=c, s=30, label=pp) for pp, c in mau.items()]
    hs += [a1.scatter([], [], c="w", edgecolors="k", marker="o", label="nhãn v4"),
           a1.scatter([], [], c="w", edgecolors="k", marker="s", label="nhãn v5")]
    fig.legend(handles=hs, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"[i] hình: {path}")


if __name__ == "__main__":
    main()
