# -*- coding: utf-8 -*-
"""
(H9) Baseline B3: công cụ phát hiện bí mật mã nguồn mở Samsung CredSweeper (MIT), có bật bộ lọc ML (model ONNX).

Với mỗi incident val/test: chạy CredSweeper trên TOÀN BỘ payload (`text`), qua bước hậu xử lý ML của nó
(`post_processing`, ngưỡng ML gần 0 để lấy xác suất của mọi phát hiện). Điểm incident = xác suất ML cao nhất trong các
phát hiện; phát hiện theo luật không dùng ML (`use_ml = False`, CredSweeper luôn báo) tính điểm 1,0; không có phát hiện
nào thì điểm 0. Ngưỡng chọn giống các baseline khác: ngưỡng cao nhất giữ 100% TP trên val, đo trên test.

Lưu ý khi đọc kết quả: CredSweeper được thiết kế cho MÃ NGUỒN (khoá API, mật khẩu trong code), không cho cấu hình thiết
bị mạng. Đây là so sánh với công cụ có sẵn, không phải đánh giá chất lượng của công cụ đó.

Điểm lưu theo id (cache) nên chạy nhiều benchmark cùng incident (nhãn v4 / v2) chỉ quét một lần.

  .venv\\Scripts\\python.exe -X utf8 code\\baseline_credsweeper.py --bench data\\processed\\pub_v4_cs2_n12000 data\\processed\\pub_v2_n12000_c5 --out runs\\h9_credsweeper
"""
import argparse
import hashlib
import json
import logging
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M   # noqa: E402

_CS = None


def _khoi_tao():
    global _CS
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    # CredentialManager gọi multiprocessing.Manager() (sinh thêm tiến trình) chỉ để tạo một list rỗng; trong tiến trình
    # con của Pool trên Windows việc này treo. Thay bằng list thường (chỉ quét tuần tự trong mỗi tiến trình).
    import types
    import credsweeper.credentials.credential_manager as cm
    cm.Manager = lambda: types.SimpleNamespace(list=list)
    from credsweeper import CredSweeper
    _CS = CredSweeper(ml_threshold=1e-9, ml_threads_limit=1)


def cham(item):
    """item = (id, text) -> (id, điểm, số phát hiện, luật của phát hiện điểm cao nhất, giây)"""
    from credsweeper.file_handler.string_content_provider import StringContentProvider
    iid, text = item
    t0 = time.time()
    cs = _CS
    cands = cs.file_scan(StringContentProvider(text.split("\n"), file_path="payload.txt"))
    cs.credential_manager.set_credentials(cands)
    cs.post_processing(None)
    creds = cs.credential_manager.get_credentials()
    best, luat = 0.0, ""
    for c in creds:
        p = c.ml_probability if isinstance(c.ml_probability, float) else 1.0
        if p > best:
            best, luat = p, c.rule_name
    cs.credential_manager.set_credentials([])
    return iid, float(best), len(creds), luat, time.time() - t0


def doc(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--prevalence", type=float, default=0.10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_p = out / "diem_cache.jsonl"
    cache = {}
    if cache_p.exists():
        for x in doc(cache_p):
            cache[x["khoa"]] = x
    tong = {}
    for b in a.bench:
        b = Path(b)
        va, te = doc(b / "val.jsonl"), doc(b / "test.jsonl")
        khoa = lambda r: r["id"] + ":" + hashlib.md5((r.get("text") or "").encode("utf-8")).hexdigest()[:12]  # noqa: E731
        can = {khoa(r): (khoa(r), r.get("text") or "") for r in va + te if khoa(r) not in cache}
        if can:
            print(f"[i] {b.name}: quét {len(can)} incident bằng CredSweeper ({a.jobs} tiến trình)...", flush=True)
            t0 = time.time()
            with Pool(a.jobs, initializer=_khoi_tao) as pool, open(cache_p, "a", encoding="utf-8") as f:
                for i, (k, s, n, luat, giay) in enumerate(pool.imap_unordered(cham, list(can.values()), chunksize=4)):
                    cache[k] = {"khoa": k, "diem": s, "so_phat_hien": n, "luat": luat, "giay": giay}
                    f.write(json.dumps(cache[k], ensure_ascii=False) + "\n")
                    if (i + 1) % 500 == 0:
                        print(f"    {i + 1}/{len(can)} ({time.time() - t0:.0f} giây)", flush=True)
        s_va = np.array([cache[khoa(r)]["diem"] for r in va])
        s_te = np.array([cache[khoa(r)]["diem"] for r in te])
        y_va = np.array([int(r["label"]) for r in va])
        y_te = np.array([int(r["label"]) for r in te])
        res = {}
        for tgt in (1.0, 0.99):
            t = M.thr_for_recall(s_va, y_va, tgt)
            res[f"recall_val{int(tgt * 100)}"] = M.summary(s_te, y_te, t, a.prevalence, 1000 if tgt == 1.0 else 0)
        giay = [cache[khoa(r)]["giay"] for r in te]
        thong = {"ti_le_co_phat_hien_test": {"TP": float(np.mean(s_te[y_te == 1] > 0)), "FP": float(np.mean(s_te[y_te == 0] > 0))},
                 "ms_moi_incident_CPU_1_luong": {"TB": 1000 * float(np.mean(giay)), "trung_vi": 1000 * float(np.median(giay)),
                                                 "p95": 1000 * float(np.percentile(giay, 95))}}
        tong[b.name] = {"phuong_phap": "B3 CredSweeper (ML ONNX)", **res, **thong}
        m = res["recall_val100"]
        print(f"[{b.name}] PR-AUC {m['PR_AUC']:.3f} | ngưỡng {m['nguong']:.4f} | TP sót {m['TP_sot']}/{m['so_TP']} | "
              f"giảm FP {m['giam_FP_%']:.1f}% | có phát hiện: TP {thong['ti_le_co_phat_hien_test']['TP']:.1%}, "
              f"FP {thong['ti_le_co_phat_hien_test']['FP']:.1%}", flush=True)
        with open(out / f"diem_test_{b.name}.csv", "w", encoding="utf-8-sig") as f:
            f.write("id,diem,nhan\n")
            for r, s, y in zip(te, s_te, y_te):
                f.write(f"{r['id']},{s:.6f},{y}\n")
    (out / "ket_qua.json").write_text(json.dumps(tong, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
