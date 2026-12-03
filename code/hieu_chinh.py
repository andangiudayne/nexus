# -*- coding: utf-8 -*-
"""
(C6) Hiệu chỉnh xác suất bằng temperature scaling (Guo và cộng sự, 2017) + tổng hợp độ ổn định ngưỡng qua nhiều seed.

1) Hiệu chỉnh: tìm nhiệt độ T trên VAL (cực tiểu NLL của sigmoid(logit / T)), báo ECE, Brier, NLL trên TEST trước/sau.
   T không đổi thứ hạng điểm, nên PR-AUC, ngưỡng theo recall và % giảm FP KHÔNG đổi; chỉ xác suất "đúng nghĩa" hơn.
     python -X utf8 code\\hieu_chinh.py --ckpt runs\\gd2_ettin-encoder-32m_v2_n12000\\best --bench data\\processed\\pub_v2_n12000

2) Nhiều seed: đọc ket_qua.json của các lần chạy (cùng benchmark, khác seed) -> trung bình, độ lệch chuẩn của ngưỡng,
   % giảm FP, số TP sót.
     python -X utf8 code\\hieu_chinh.py --seed-runs runs\\gd2_ettin-encoder-32m_v2_n12000,runs\\c6_seed1,runs\\c6_seed2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import IncidentDataset, make_collate       # noqa: E402
from evaluate import load_model, yhard               # noqa: E402
from train import load_rows                          # noqa: E402


@torch.no_grad()
def logits(model, rows, tok, cfg, device):
    dl = DataLoader(IncidentDataset(rows, cfg["rule_names"], tok, cfg["k"], cfg["max_len"]), batch_size=32,
                    collate_fn=make_collate(tok, cfg["k"], cfg["max_len"]))
    out = []
    for b in dl:
        o = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["win_mask"].to(device),
                  b["win_rule"].to(device), b["rule_vec"].to(device), b["host_id"].to(device))
        out += o["logit"].float().cpu().tolist()
    return np.array(out)


def do_do(z, y, T=1.0, bins=15):
    p = 1 / (1 + np.exp(-z / T))
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    nll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    brier = float(np.mean((p - y) ** 2))
    ece, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"NLL": nll, "Brier": brier, "ECE": float(ece)}


def tim_T(z, y):
    lt = torch.zeros(1, requires_grad=True)          # T = exp(lt) > 0
    zt, yt = torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(zt / lt.exp().double(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(lt.detach().exp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--bench")
    ap.add_argument("--seed-runs", default=None, help="các thư mục run (có danh_gia/ket_qua.json), phân cách bằng dấu phẩy")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.ckpt:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, tok, cfg = load_model(a.ckpt, device)
        va, te = load_rows(Path(a.bench) / "val.jsonl"), load_rows(Path(a.bench) / "test.jsonl")
        yva, yte = yhard(va).astype(float), yhard(te).astype(float)
        zva, zte = logits(model, va, tok, cfg, device), logits(model, te, tok, cfg, device)
        T = tim_T(zva, yva)
        kq = {"T": T, "val_truoc": do_do(zva, yva), "val_sau": do_do(zva, yva, T),
              "test_truoc": do_do(zte, yte), "test_sau": do_do(zte, yte, T)}
        out = Path(a.out or Path(a.ckpt).parent / "hieu_chinh")
        out.mkdir(parents=True, exist_ok=True)
        (out / "nhiet_do.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(kq, ensure_ascii=False, indent=2))

    if a.seed_runs:
        rows = []
        for d in a.seed_runs.split(","):
            k = json.loads((Path(d.strip()) / "danh_gia" / "ket_qua.json").read_text(encoding="utf-8"))
            dl = [r for r in k["ket_qua"] if r["phuong_phap"].startswith("DL")][0]["recall_val100"]
            rows.append({"run": d.strip(), "nguong": dl["nguong"], "PR_AUC": dl["PR_AUC"], "giam_FP_%": dl["giam_FP_%"],
                         "TP_sot": dl["TP_sot"]})
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        for key in ("nguong", "PR_AUC", "giam_FP_%", "TP_sot"):
            v = np.array([r[key] for r in rows], float)
            print(f"{key}: trung bình {v.mean():.4f}, độ lệch chuẩn {v.std(ddof=1) if len(v) > 1 else 0:.4f}, "
                  f"nhỏ nhất {v.min():.4f}, lớn nhất {v.max():.4f}")


if __name__ == "__main__":
    main()
