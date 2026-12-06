# -*- coding: utf-8 -*-
"""
(H12) In ra (KHÔNG chạy) toàn bộ lệnh để tái lập các bảng trong BAO_CAO_CUOI_KY.md, kèm bảng seed -> thư mục run.

  python -X utf8 code\\tai_lap_bang_chinh.py            # in lệnh PowerShell
  python -X utf8 code\\tai_lap_bang_chinh.py --bash     # in lệnh bash (dấu / và \\ nối dòng)

Lệnh giả định đã cài .venv và tải dữ liệu, model công khai (`python scripts\\tai_ve.py`, xem HUONG_DAN_MAY_MOI.md).
Thời gian ghi kèm là thời gian đo trên RTX 5060 Ti khi chạy song song 2–4 việc (docs/moi_truong.md).
"""
import argparse

PY = r".venv\Scripts\python.exe"
GD1 = r"runs\gd1_ettin-encoder-32m_daydu\best"
GD1_MMBERT = r"runs\gd1_mmBERT-base_daydu\best"
GD1_CRED = r"runs\gd1_ettin-encoder-32m_creddata\best"

BENCH = {   # tên thư mục -> cờ build_public_bench.py (đều --n 12000, seed dữ liệu mặc định 2026)
    "pub_v4_cs2_n12000": "--nhan-v4 --cua-so-v2",
    "pub_v2_n12000_c5": "--nhan-v2 --cua-so-v2",
    "pub_v4_cs2_n12000_c7": "--nhan-v4 --cua-so-v2 --giu-rieng-hang juniper",
    "h1_v4_chia1": "--nhan-v4 --cua-so-v2 --muoi-chia chia1",
    "h1_v4_chia2": "--nhan-v4 --cua-so-v2 --muoi-chia chia2",
    "h1_v4_chia3": "--nhan-v4 --cua-so-v2 --muoi-chia chia3",
    "h1_v2_chia1": "--nhan-v2 --cua-so-v2 --muoi-chia chia1",
    "h1_v2_chia2": "--nhan-v2 --cua-so-v2 --muoi-chia chia2",
    "h1_v2_chia3": "--nhan-v2 --cua-so-v2 --muoi-chia chia3",
    "h3_v4_cs2_huawei": "--nhan-v4 --cua-so-v2 --cfg-da-hang --giu-rieng-hang huawei",
    "h4_v4_cs2_vodai": "--nhan-v4 --cua-so-v2 --vo-dai",
}

# bảng -> [(benchmark, seed, thư mục run, cờ train thêm, init)]
def runs():
    R = {}
    R["Bảng 1 (nhãn v4, 5 seed)"] = [("pub_v4_cs2_n12000", s, f"n2_v4_cs2_s{s}", "", GD1) for s in (2026, 1, 2, 3, 4)]
    R["Bảng 2 (nhãn v2, 5 seed)"] = ([("pub_v2_n12000_c5", s, r, "", GD1) for s, r in
                                      ((2026, "c5_cua_so_v2"), (1, "c5_cua_so_v2_seed1"), (2, "c5_cua_so_v2_seed2"))]
                                     + [("pub_v2_n12000_c5", s, f"n2_v2_cs2_s{s}", "", GD1) for s in (3, 4)])
    abl = [("khong_luat", "--no-rules"), ("khong_host", "--no-host"), ("chi_attn", "--pooling attn"), ("bce", "--gamma 0"),
           ("khong_gd1", None)]
    R["Bảng 3 (ablation, 3 seed; dòng 'chính thức' = Bảng 1 seed 2026/1/2)"] = [
        ("pub_v4_cs2_n12000", s, f"n3_{t}_s{s}", c or "", None if c is None else GD1) for t, c in abl for s in (2026, 1, 2)]
    R["Bảng 5 (Juniper chưa thấy, 5 seed)"] = ([("pub_v4_cs2_n12000_c7", s, f"n5_v4_c7_s{s}", "", GD1) for s in (2026, 1, 2)]
                                              + [("pub_v4_cs2_n12000_c7", s, f"h3_juniper_v4_s{s}", "", GD1) for s in (3, 4)])
    R["Bảng H3 (Huawei chưa thấy, 3 seed)"] = [("h3_v4_cs2_huawei", s, f"h3_huawei_v4_s{s}", "", GD1) for s in (2026, 1, 2)]
    R["Bảng H1 (3 cách chia × 2 nhãn × 3 seed)"] = [(f"h1_{nh}_chia{k}", s, f"h1_{nh}_chia{k}_s{s}", "", GD1)
                                                   for nh in ("v4", "v2") for k in (1, 2, 3) for s in (2026, 1, 2)]
    R["Bảng H4 (payload dài, 3 seed)"] = [("h4_v4_cs2_vodai", s, f"h4_vodai_v4_s{s}", "", GD1) for s in (2026, 1, 2)]
    mm = r"--encoder models\mmBERT-base"
    R["Bảng 5.3 (mmBERT-base, 3 seed)"] = ([("pub_v4_cs2_n12000", 2026, "n6_mmbert_v4_s2026", mm, GD1_MMBERT)]
                                         + [("pub_v4_cs2_n12000", s, f"h5_mmbert_v4_s{s}", mm, GD1_MMBERT) for s in (1, 2)])
    R["Bảng 5.5 (giai đoạn 1 có CredData, 3 seed)"] = [("pub_v4_cs2_n12000", s, f"h11_creddata_v4_s{s}", "", GD1_CRED)
                                                      for s in (2026, 1, 2)]
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bash", action="store_true")
    a = ap.parse_args()
    sep = "/" if a.bash else "\\"
    py = ".venv/Scripts/python.exe" if a.bash else PY
    p = (lambda s: s.replace("\\", "/")) if a.bash else (lambda s: s)
    L = ["# ===== 0. Môi trường (một lần) =====",
         "#   python -m venv .venv ; .venv\\Scripts\\pip install -r requirements.txt   (torch CUDA: xem HUONG_DAN_MAY_MOI.md)",
         f"{py} -X utf8 scripts{sep}tai_ve.py              # tải dữ liệu + model công khai (~4,4 GB), ghi data/MANIFEST_TAI_VE.json",
         "", "# ===== 1. Dữ liệu giai đoạn 1 và benchmark (mỗi benchmark khoảng 2–3 phút CPU) =====",
         p(f"{py} -I -X utf8 code\\build_aux.py --prowl 150000 --issue 100000 --out data\\processed\\aux_gd1_daydu")]
    for b, c in BENCH.items():
        L.append(p(f"{py} -I -X utf8 code\\build_public_bench.py --n 12000 {c} --out data\\processed\\{b}"))
    L += ["", "# ===== 2. Giai đoạn 1 (một lần, khoảng 5 phút GPU) =====",
          p(f"{py} -X utf8 code\\train.py --train data\\processed\\aux_gd1_daydu\\train.jsonl --val data\\processed\\aux_gd1_daydu\\val.jsonl "
            f"--out runs\\gd1_ettin-encoder-32m_daydu --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 2000"),
          "# mmBERT-base (mục 5.3):",
          p(f"{py} -X utf8 code\\train.py --train data\\processed\\aux_gd1_daydu\\train.jsonl --val data\\processed\\aux_gd1_daydu\\val.jsonl "
            f"--out runs\\gd1_mmBERT-base_daydu --encoder models\\mmBERT-base --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 2000"),
          "# CredData (mục 5.5): tải và đọc bằng code\\creddata_doc.py (xem TIEN_DO mục 10.1, H11), rồi:",
          p(f"{py} -I -X utf8 code\\build_aux.py --prowl 150000 --issue 100000 --creddata --out data\\processed\\aux_gd1_daydu_creddata"),
          p(f"{py} -X utf8 code\\train.py --train data\\processed\\aux_gd1_daydu_creddata\\train.jsonl --val data\\processed\\aux_gd1_daydu_creddata\\val.jsonl "
            f"--out runs\\gd1_ettin-encoder-32m_creddata --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 2000"),
          "", "# ===== 3. Giai đoạn 2 + đánh giá: mỗi dòng bảng dưới đây là một run (khoảng 12–40 phút GPU) ====="]
    seen = set()
    bang_seed = []
    for ten, ds in runs().items():
        L.append(f"# --- {ten}")
        for b, s, r, them, init in ds:
            bang_seed.append((ten, b, s, r))
            if r in seen:
                continue
            seen.add(r)
            B = f"data\\processed\\{b}"
            tr = (f"{py} -X utf8 code\\train.py --train {B}\\train.jsonl --val {B}\\val.jsonl --out runs\\{r} --epochs 3 --bs 8 "
                  f"--accum 2 --eval-every 200 --seed {s}" + (f" --init {init}" if init else "") + (f" {them}" if them else ""))
            ev = (f"{py} -X utf8 code\\evaluate.py --ckpt runs\\{r}\\best --train {B}\\train.jsonl --val {B}\\val.jsonl "
                  f"--test {B}\\test.jsonl --out runs\\{r}\\danh_gia --ket-hop")
            L += [p(tr), p(ev)]
    L += ["", "# ===== 4. Gom bảng, khoảng tin cậy, baseline B3/B4, tổng quát hoá, độ trễ, hình =====",
          p(f"{py} -X utf8 code\\bang_nhieu_seed.py --out runs\\n2_bang --nhom \"Nhãn v4=runs\\n2_v4_cs2_s2026,runs\\n2_v4_cs2_s1,"
            f"runs\\n2_v4_cs2_s2,runs\\n2_v4_cs2_s3,runs\\n2_v4_cs2_s4\" \"Nhãn v2=runs\\c5_cua_so_v2,runs\\c5_cua_so_v2_seed1,"
            f"runs\\c5_cua_so_v2_seed2,runs\\n2_v2_cs2_s3,runs\\n2_v2_cs2_s4\""),
          p(f"{py} -X utf8 code\\khoang_tin_cay.py --out runs\\h2_ktc --nhom \"N2 nhãn v4=pub_v4_cs2_n12000:n2_v4_cs2_s2026,"
            f"n2_v4_cs2_s1,n2_v4_cs2_s2,n2_v4_cs2_s3,n2_v4_cs2_s4\" \"N2 nhãn v2=pub_v2_n12000_c5:c5_cua_so_v2,c5_cua_so_v2_seed1,"
            f"c5_cua_so_v2_seed2,n2_v2_cs2_s3,n2_v2_cs2_s4\""),
          p(f"{py} -X utf8 code\\bang_chia_lai.py --out runs\\h1_bang"),
          p(f"{py} -X utf8 code\\baseline_credsweeper.py --bench data\\processed\\pub_v4_cs2_n12000 data\\processed\\pub_v2_n12000_c5 "
            f"--out runs\\h9_credsweeper"),
          p(f"{py} -X utf8 code\\baseline_llm.py --bench data\\processed\\pub_v4_cs2_n12000 --model models\\Qwen2.5-7B-Instruct "
            f"--out runs\\h10_llm --bs 4      # cần tải Qwen2.5-7B-Instruct (.safetensors), xem phụ lục báo cáo"),
          p(f"{py} -X utf8 code\\tong_quat_hoa.py --danh-gia runs\\n5_v4_c7_s2026\\danh_gia --test data\\processed\\pub_v4_cs2_n12000_c7\\test.jsonl "
            f"--them-tfidf data\\processed\\pub_v4_cs2_n12000_c7\\train.jsonl   # lặp cho từng run tổng quát hoá"),
          p(f"{py} -X utf8 code\\duong_recall.py --ckpt runs\\n2_v4_cs2_s2026\\best --bench data\\processed\\pub_v4_cs2_n12000 "
            f"--out runs\\n4_duong_recall --hinh docs\\hinh\\duong_recall_giam_fp.png"),
          p(f"{py} -X utf8 code\\xuat_onnx.py --ckpt runs\\n2_v4_cs2_s2026\\best --data data\\processed\\pub_v4_cs2_n12000\\test.jsonl "
            f"--cua-so-v2 --threads 4 --out runs\\h4_do_tre_thuong"),
          p(f"{py} -X utf8 code\\ve_hinh.py"),
          "", "# ===== Bảng seed -> thư mục run ====="]
    L += ["# | Bảng | Benchmark | Seed | Thư mục run |", "# |---|---|---|---|"]
    L += [f"# | {t} | {b} | {s} | runs/{r} |" for t, b, s, r in bang_seed]
    print("\n".join(L))


if __name__ == "__main__":
    main()
