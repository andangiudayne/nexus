# -*- coding: utf-8 -*-
"""
Chạy TRỌN GÓI trên máy mới: tải dữ liệu + model công khai -> dựng dữ liệu -> huấn luyện 2 giai đoạn -> đánh giá.

  python chay_tat_ca.py                     # chuẩn: benchmark 3.000 incident, nhãn v2, ettin-32m, giai đoạn 2 chạy 2 epoch
  python chay_tat_ca.py --nhanh             # chạy thử vài phút để kiểm tra máy (kết quả KHÔNG dùng để báo cáo)
  python chay_tat_ca.py --day-du            # đầy đủ: dùng hết dữ liệu có nhãn, benchmark 12.000, huấn luyện lâu hơn
  python chay_tat_ca.py --day-du --so-sanh-backbone   # như trên, lặp qua 5 backbone rồi in bảng so sánh (RẤT lâu trên CPU)
  python chay_tat_ca.py --encoder models/mmBERT-small # đổi backbone
  python chay_tat_ca.py --bo-qua-tai        # đã tải dữ liệu/model rồi

Bước nào đã có kết quả thì tự bỏ qua (bị ngắt thì chạy lại đúng lệnh cũ). Muốn làm lại một bước: xoá thư mục đầu ra của bước đó.
Mọi thứ chỉ dùng dữ liệu và luật CÔNG KHAI (code/regex_cong_khai.txt).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
BACKBONES = ["ettin-encoder-32m", "mmBERT-small", "ettin-encoder-150m", "SecureBERT2.0-base", "mmBERT-base"]


def chay(ten, args, isolated=False):
    cmd = [PY] + (["-I"] if isolated else []) + ["-X", "utf8"] + [str(a) for a in args]
    print(f"\n=== {ten} ===\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[!] Bước '{ten}' lỗi (mã {r.returncode}). Sửa lỗi rồi chạy lại lệnh cũ; các bước đã xong sẽ được bỏ qua.")
    print(f"=== xong '{ten}' sau {(time.time() - t0) / 60:.1f} phút ===", flush=True)


def da_co(p):
    return Path(p).exists() and any(Path(p).iterdir())


def kiem_tra_thu_vien():
    thieu = []
    for m in ("torch", "transformers", "sklearn", "pandas", "pyarrow", "safetensors", "huggingface_hub"):
        try:
            __import__(m)
        except ImportError:
            thieu.append(m)
    if thieu:
        sys.exit(f"[!] Thiếu thư viện: {', '.join(thieu)}\n    Cài: pip install -r requirements.txt\n"
                 "    (torch bản CPU: pip install torch --index-url https://download.pytorch.org/whl/cpu)")


def kiem_tra_tai_ve(encoders):
    mf = ROOT / "data" / "MANIFEST_TAI_VE.json"
    if not mf.exists():
        return ["(chưa có MANIFEST)"]
    m = json.loads(mf.read_text(encoding="utf-8"))
    can = ["zenodo_issue_reports_54k", "prowl_secrets", "egemma_synthetic", "batfish_configs", "netconfigqa21",
           "netpilot_labs", "claude_code_traces_mimo", "claude_code_traces_fable5", "multivendor_cli"]
    for e in encoders:   # encoder tải về phải có trong MANIFEST; encoder tự huấn luyện (ví dụ DAPT, C1) chỉ cần có .safetensors
        p = Path(e).resolve()
        if (ROOT / "models").resolve() == p.parent and (p.name in m or not list(p.glob("*.safetensors"))):
            can.append(p.name)
    return [k for k in can if m.get(k, {}).get("trang_thai") != "OK"]


def huan_luyen_va_danh_gia(a, encoder, d_aux, d_pub, hau_to):
    ten_bb = Path(encoder).name
    r_gd1 = ROOT / "runs" / f"gd1_{ten_bb}{a.cau_hinh}"
    r_gd2 = ROOT / "runs" / f"gd2_{ten_bb}_{hau_to}{a.gd1_khac}"

    if (r_gd1 / "best").exists():
        print(f"\n[bỏ qua] 4/6 giai đoạn 1 ({ten_bb}) đã có: {r_gd1 / 'best'}")
    else:
        chay(f"4/6 Huấn luyện giai đoạn 1 ({ten_bb})",
             [ROOT / "code" / "train.py", "--train", d_aux / "train.jsonl", "--val", d_aux / "val.jsonl",
              "--out", r_gd1, "--encoder", encoder, "--epochs", 1, "--bs", 16, "--accum", 1, "--k", 1,
              "--limit-val", 2000, "--max-steps", a.buoc_gd1])

    if (r_gd2 / "best").exists():
        print(f"\n[bỏ qua] 5/6 giai đoạn 2 ({ten_bb}) đã có: {r_gd2 / 'best'}")
    else:
        args = [ROOT / "code" / "train.py", "--train", d_pub / "train.jsonl", "--val", d_pub / "val.jsonl",
                "--init", r_gd1 / "best", "--out", r_gd2, "--encoder", encoder,
                "--epochs", a.epochs, "--bs", 8, "--accum", 2, "--eval-every", 200]
        if a.nhanh:
            args += ["--max-steps", 20]
        chay(f"5/6 Huấn luyện giai đoạn 2 ({ten_bb})", args)

    out = r_gd2 / "danh_gia"
    if (out / "BANG_KET_QUA.md").exists():
        print(f"\n[bỏ qua] 6/6 đánh giá ({ten_bb}) đã có: {out}")
    else:
        chay(f"6/6 Đánh giá với 3 baseline ({ten_bb})",
             [ROOT / "code" / "evaluate.py", "--ckpt", r_gd2 / "best", "--train", d_pub / "train.jsonl",
              "--val", d_pub / "val.jsonl", "--test", d_pub / "test.jsonl", "--out", out])
    return out / "BANG_KET_QUA.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="số incident của benchmark (mặc định 3000; --day-du: 12000)")
    ap.add_argument("--epochs", type=int, default=None, help="số epoch giai đoạn 2 (mặc định 2; --day-du: 3)")
    ap.add_argument("--nhan", choices=["v1", "v2"], default="v2", help="quy tắc nhãn benchmark")
    ap.add_argument("--encoder", default=str(ROOT / "models" / "ettin-encoder-32m"))
    ap.add_argument("--nhanh", action="store_true", help="chạy thử: 600 incident, mỗi giai đoạn 20 bước")
    ap.add_argument("--day-du", action="store_true",
                    help="dùng hết dữ liệu có nhãn (Issue Reports đầy đủ, 150k Prowl), benchmark 12.000, 2.000 bước giai đoạn 1")
    ap.add_argument("--so-sanh-backbone", action="store_true", help=f"lặp qua {len(BACKBONES)} backbone: {', '.join(BACKBONES)}")
    ap.add_argument("--bo-qua-tai", action="store_true", help="bỏ qua bước tải dữ liệu/model")
    # --- tuỳ chọn mở rộng (mặc định None = giữ đúng cấu hình của chế độ đang chọn)
    ap.add_argument("--prowl", type=int, default=None, help="số mẫu Prowl cho giai đoạn 1 (mặc định theo chế độ; tối đa 503027)")
    ap.add_argument("--issue", type=int, default=None, help="số mẫu Issue Reports cho giai đoạn 1 (mặc định theo chế độ)")
    ap.add_argument("--buoc-gd1", type=int, default=None, help="số bước giai đoạn 1 (mặc định theo chế độ)")
    ap.add_argument("--ten", default="", help="tên thí nghiệm, thêm vào tên benchmark và thư mục giai đoạn 2 (ví dụ b1)")
    ap.add_argument("--fp-y-dinh", type=float, default=0.0, help="(B1) tỉ lệ FP ý định->cấu hình từ telecom_intent_config")
    ap.add_argument("--fp-cfg-ngan", type=float, default=0.0, help="(B1) tỉ lệ FP đoạn cấu hình công khai ngắn không bí mật")
    ap.add_argument("--cfg-da-hang", action="store_true", help="(B2) thêm cấu hình đa hãng công khai vào benchmark")
    ap.add_argument("--vo-dai", action="store_true", help="(B3) vỏ SWE-agent + payload dài hàng chục–hàng trăm KB")
    a = ap.parse_args()
    kiem_tra_thu_vien()

    if a.nhanh:
        a.n, a.epochs, buoc_gd1, a.cau_hinh = 600, 1, 20, "_thu"
        n_issue, n_prowl, ten_aux = 20000, 20000, "aux_gd1"
    elif a.day_du:
        a.n, a.epochs = a.n or 12000, a.epochs or 3
        buoc_gd1, a.cau_hinh = 2000, "_daydu"
        n_issue, n_prowl, ten_aux = 100000, 150000, "aux_gd1_daydu"
    else:
        a.n, a.epochs = a.n or 3000, a.epochs or 2
        buoc_gd1, a.cau_hinh = 300, ""
        n_issue, n_prowl, ten_aux = 20000, 20000, "aux_gd1"
    # đổi dữ liệu/số bước giai đoạn 1 -> thư mục riêng, không dùng nhầm kết quả của cấu hình mặc định
    cau_hinh_goc = a.cau_hinh
    if (a.prowl or n_prowl) != n_prowl or (a.issue or n_issue) != n_issue:
        n_prowl, n_issue = a.prowl or n_prowl, a.issue or n_issue
        ten_aux = f"aux_gd1_p{n_prowl}_i{n_issue}"
        a.cau_hinh += f"_p{n_prowl}_i{n_issue}"
    a.buoc_gd1 = a.buoc_gd1 or buoc_gd1
    if a.buoc_gd1 != buoc_gd1:
        a.cau_hinh += f"_s{a.buoc_gd1}"
    a.gd1_khac = a.cau_hinh[len(cau_hinh_goc):]   # giai đoạn 2 khởi tạo từ giai đoạn 1 khác -> thư mục gd2 cũng khác
    encoders = [str(ROOT / "models" / b) for b in BACKBONES] if a.so_sanh_backbone else [a.encoder]
    hau_to = f"{a.nhan}_n{a.n}" + ("_thu" if a.nhanh else "") + (f"_{a.ten}" if a.ten else "")
    d_aux = ROOT / "data" / "processed" / ten_aux
    d_pub = ROOT / "data" / "processed" / f"pub_{hau_to}"

    # 1. Tải
    if not a.bo_qua_tai:
        chay("1/6 Tải dữ liệu + model công khai (~4,3 GB)", [ROOT / "scripts" / "tai_ve.py"], isolated=True)
    thieu = kiem_tra_tai_ve(encoders)
    if thieu:
        sys.exit(f"[!] Chưa tải được: {', '.join(thieu)}. Chạy lại (có thể do mạng), hoặc tải riêng: "
                 f"python -I -X utf8 scripts/tai_ve.py --ten <tên>")

    # 2. Dữ liệu giai đoạn 1
    if da_co(d_aux):
        print(f"\n[bỏ qua] 2/6 dữ liệu giai đoạn 1 đã có: {d_aux}")
    else:
        chay("2/6 Dựng dữ liệu giai đoạn 1", [ROOT / "code" / "build_aux.py", "--prowl", n_prowl, "--issue", n_issue,
                                              "--out", d_aux], isolated=True)

    # 3. Benchmark
    if da_co(d_pub):
        print(f"\n[bỏ qua] 3/6 benchmark đã có: {d_pub}")
    else:
        args = [ROOT / "code" / "build_public_bench.py", "--n", a.n, "--out", d_pub]
        if a.nhan == "v2":
            args.append("--nhan-v2")
        if a.fp_y_dinh > 0:
            args += ["--fp-y-dinh", a.fp_y_dinh]
        if a.fp_cfg_ngan > 0:
            args += ["--fp-cfg-ngan", a.fp_cfg_ngan]
        if a.cfg_da_hang:
            args.append("--cfg-da-hang")
        if a.vo_dai:
            args.append("--vo-dai")
        chay(f"3/6 Dựng benchmark {a.n} incident (nhãn {a.nhan})", args, isolated=True)

    # 4–6. Huấn luyện + đánh giá cho từng backbone
    bangs = [(Path(e).name, huan_luyen_va_danh_gia(a, e, d_aux, d_pub, hau_to)) for e in encoders]

    print("\n" + "=" * 70)
    for ten_bb, bang in bangs:
        print(f"\n### {ten_bb}: {bang}")
        if bang.exists():
            print(bang.read_text(encoding="utf-8"))
    if a.nhanh:
        print("(Chế độ --nhanh: chỉ để kiểm tra máy chạy được, số liệu KHÔNG dùng để báo cáo.)")


if __name__ == "__main__":
    main()
