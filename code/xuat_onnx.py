# -*- coding: utf-8 -*-
"""
(C8) Xuất HybridMIL sang ONNX và đo độ trễ MỖI INCIDENT trên CPU (batch = 1, như khi chấm từng cảnh báo).

  python -X utf8 code\\xuat_onnx.py --ckpt runs\\gd2_ettin-encoder-32m_v2_n12000\\best --data data\\processed\\pub_v2_n12000\\test.jsonl --n 500

Đo 3 mức (mỗi mức: trung bình, trung vị, p95, ms/incident):
  1. "chi_model_onnx"      : chỉ chạy model ONNX (onnxruntime, CPU)
  2. "chi_model_torch_cpu" : cùng việc bằng PyTorch trên CPU (để so)
  3. "dau_cuoi_onnx"       : quét regex + cắt cửa sổ trên payload thô + tokenize + model ONNX
Kiểm tra thêm: điểm ONNX khớp điểm PyTorch (sai lệch tuyệt đối lớn nhất).
Đầu ra: <ckpt>/../onnx/hybridmil.onnx và do_tre.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                   # noqa: E402
from data import IncidentDataset, make_collate       # noqa: E402
from evaluate import load_model                      # noqa: E402

TEN_VAO = ["input_ids", "attention_mask", "win_mask", "win_rule", "rule_vec", "host_id"]


class BocOnnx(nn.Module):
    """Bản forward không rẽ nhánh theo dữ liệu (để xuất ONNX): mã hoá MỌI cửa sổ rồi che bằng win_mask.
    Cửa sổ đệm bị loại ở attention (softmax có mặt nạ) và max-pool, nên điểm incident giống forward gốc."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, win_mask, win_rule, rule_vec, host_id):
        m = self.m
        B, K, L = input_ids.shape
        win_mask = win_mask > 0
        h = m.encode(input_ids.reshape(B * K, L), attention_mask.reshape(B * K, L)).view(B, K, -1)
        h = h * win_mask.unsqueeze(-1).to(h.dtype) + m.win_rule_emb(win_rule)
        z = m.proj(h)
        neg = torch.finfo(z.dtype).min
        a = m.att_w(torch.tanh(m.att_v(z)) * torch.sigmoid(m.att_u(z))).squeeze(-1)
        a = torch.softmax(a.masked_fill(~win_mask, neg), dim=1)
        parts = [(a.unsqueeze(-1) * z).sum(1)]
        if m.pooling == "attn+max":
            parts.append(z.masked_fill(~win_mask.unsqueeze(-1), neg).max(1).values.clamp(min=-1e4))
        if m.use_rules:
            parts.append(m.rule_mlp(rule_vec))
        if m.use_host:
            parts.append(m.host_emb(host_id))
        return torch.sigmoid(m.head(torch.cat(parts, -1)).squeeze(-1))


def thong_ke(ms):
    ms = np.asarray(ms)
    return {"trung_binh_ms": float(ms.mean()), "trung_vi_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "n": int(len(ms))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4, help="số luồng CPU cho cả onnxruntime và torch")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cua-so-v2", action="store_true", help="đầu-cuối: cắt cửa sổ kiểu v2 (C5) thay vì kiểu cũ")
    ap.add_argument("--int8", action="store_true", help="đo thêm bản lượng tử hoá INT8 động (onnxruntime.quantization)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out or Path(a.ckpt).parent / "onnx")
    out.mkdir(parents=True, exist_ok=True)

    model, tok, cfg = load_model(a.ckpt, "cpu")
    boc = BocOnnx(model).eval()
    rows = list(C.read_jsonl(a.data))[: a.n]
    rules = C.load_rules()
    collate = make_collate(tok, cfg["k"], cfg["max_len"])
    ds = IncidentDataset([{**r, "text": (r.get("text") or "")[:600]} for r in rows], cfg["rule_names"], tok, cfg["k"], cfg["max_len"])

    def vao(b):
        return (b["input_ids"], b["attention_mask"], b["win_mask"].to(torch.int64), b["win_rule"], b["rule_vec"], b["host_id"])

    mau = vao(collate([ds[0], ds[1]]))
    f = out / "hybridmil.onnx"
    dyn = {"input_ids": {0: "B", 1: "K", 2: "L"}, "attention_mask": {0: "B", 1: "K", 2: "L"}, "win_mask": {0: "B", 1: "K"},
           "win_rule": {0: "B", 1: "K"}, "rule_vec": {0: "B"}, "host_id": {0: "B"}}
    with torch.no_grad():
        torch.onnx.export(boc, mau, str(f), input_names=TEN_VAO, output_names=["p_tp"], dynamic_axes=dyn,
                          opset_version=18, dynamo=False)
    print(f"[i] đã xuất {f} ({f.stat().st_size / 1e6:.1f} MB)")

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])

    t_onnx, t_torch, lech = [], [], []
    for i in range(len(ds)):
        x = vao(collate([ds[i]]))
        feed = {k: v.numpy() for k, v in zip(TEN_VAO, x)}
        t0 = time.perf_counter()
        p1 = sess.run(None, feed)[0]
        t_onnx.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        with torch.no_grad():
            p2 = boc(*x).numpy()
        t_torch.append(1000 * (time.perf_counter() - t0))
        with torch.no_grad():   # forward gốc của model (có rẽ nhánh) để kiểm tra bản bọc
            p3 = torch.sigmoid(model(x[0], x[1], x[2] > 0, x[3], x[4], x[5])["logit"]).numpy()
        lech.append(float(max(abs(p1 - p2).max(), abs(p1 - p3).max())))

    # đầu-cuối: từ payload thô (đã cắt 12.000 ký tự khi lưu benchmark) -> regex + cửa sổ -> tokenize -> ONNX
    t_dc, dai, n_cs, cs_khac = [], [], [], 0
    for r in rows:
        t0 = time.perf_counter()
        rec = C.featurize_record({"text": r["text"]}, rules, k=cfg["k"], cua_so_v2=a.cua_so_v2)
        rec.update({"id": r["id"], "dest_host": r.get("dest_host", ""), "label": 0})
        x = vao(collate([IncidentDataset([rec], cfg["rule_names"], tok, cfg["k"], cfg["max_len"])[0]]))
        sess.run(None, {k: v.numpy() for k, v in zip(TEN_VAO, x)})
        t_dc.append(1000 * (time.perf_counter() - t0))
        dai.append(len(r["text"]))
        n_cs.append(len(rec.get("windows") or []))
        # (H4) cửa sổ cắt lại từ payload đã lưu có giống cửa sổ trong benchmark không (khác nếu payload đã bị cắt bớt)
        cs_khac += [w["window"] for w in rec.get("windows") or []] != [w["window"] for w in r.get("windows") or []]

    kq = {"ckpt": str(a.ckpt), "threads": a.threads, "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
          "cua_so_v2": a.cua_so_v2, "so_cua_so_TB": float(np.mean([len(r.get("windows") or []) for r in rows])),
          "chi_model_onnx": thong_ke(t_onnx[5:]), "chi_model_torch_cpu": thong_ke(t_torch[5:]),
          "dau_cuoi_onnx": thong_ke(t_dc[5:]), "sai_lech_diem_onnx_vs_torch_max": float(max(lech)),
          "kich_thuoc_onnx_MB": round(f.stat().st_size / 1e6, 1),
          "ghi_chu": "batch 1; bỏ 5 lần đầu (khởi động); payload đầu-cuối là trường text đã lưu trong benchmark "
                     "(12.000 ký tự đầu, trừ khi benchmark dựng với --giu-toan-van)"}
    # (H4) độ dài payload thực sự đưa vào đầu-cuối, và độ trễ theo nhóm độ dài
    dai_, tdc_ = np.asarray(dai[5:]), np.asarray(t_dc[5:])
    kq["payload_dau_cuoi_ky_tu"] = {"trung_vi": float(np.median(dai_)), "p90": float(np.percentile(dai_, 90)), "max": int(dai_.max())}
    kq["so_cua_so_dau_cuoi_TB"] = float(np.mean(n_cs[5:]))
    kq["so_incident_cua_so_khac_benchmark"] = int(cs_khac)
    for ten, lo, hi in (("duoi_10KB", 0, 10_000), ("10_100KB", 10_000, 100_000), ("tren_100KB", 100_000, 10 ** 9)):
        m = (dai_ >= lo) & (dai_ < hi)
        if m.any():
            kq[f"dau_cuoi_onnx_{ten}"] = thong_ke(tdc_[m])
    if a.int8:   # lượng tử hoá INT8 động: trọng số Linear/MatMul về int8, tính toán vẫn trên CPU
        from onnxruntime.quantization import QuantType, quantize_dynamic
        f8 = out / "hybridmil_int8.onnx"
        quantize_dynamic(str(f), str(f8), weight_type=QuantType.QInt8)
        s8 = ort.InferenceSession(str(f8), so, providers=["CPUExecutionProvider"])
        t8, lech8 = [], []
        for i in range(len(ds)):
            x = vao(collate([ds[i]]))
            feed = {k: v.numpy() for k, v in zip(TEN_VAO, x)}
            t0 = time.perf_counter()
            p8 = s8.run(None, feed)[0]
            t8.append(1000 * (time.perf_counter() - t0))
            lech8.append(float(abs(p8 - sess.run(None, feed)[0]).max()))
        kq["int8_chi_model_onnx"] = thong_ke(t8[5:])
        kq["int8_sai_lech_diem_max"] = float(max(lech8))
        kq["int8_sai_lech_diem_trung_binh"] = float(np.mean(lech8))
        kq["int8_kich_thuoc_MB"] = round(f8.stat().st_size / 1e6, 1)
    (out / "do_tre.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(kq, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
