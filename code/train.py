# -*- coding: utf-8 -*-
"""
Huấn luyện HybridMIL (CPU chạy được; có GPU thì tự dùng).

Ví dụ (chạy từ D:\\nexus):
  # Giai đoạn 1 (tuỳ chọn): học "đâu là secret thật" trên dữ liệu phụ (Prowl / issue reports / egemma)
  D:\\anaconda\\python.exe -X utf8 code\\train.py --train data\\processed\\aux_gd1\\train.jsonl --val data\\processed\\aux_gd1\\val.jsonl --out runs\\stage1_aux --epochs 1
  # Giai đoạn 2: benchmark công khai NexusLeak-Pub
  D:\\anaconda\\python.exe -X utf8 code\\train.py --train data\\processed\\pub\\train.jsonl --val data\\processed\\pub\\val.jsonl --init runs\\stage1_aux\\best --out runs\\stage2_pub

Đầu ra: <out>/best/{model.pt, config.json, tokenizer...}, <out>/log.jsonl
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                   # noqa: E402
import metrics as M                                  # noqa: E402
from data import IncidentDataset, make_collate       # noqa: E402
from model import HybridMIL, focal_bce               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_rows(paths, exclude_holdout=False, limit=None, seed=0):
    rows = []
    for p in str(paths).split(","):
        rows += list(C.read_jsonl(p.strip()))
    if exclude_holdout:
        rows = [r for r in rows if not (r.get("meta") or {}).get("holdout")]
    rows = [r for r in rows if r.get("label_soft") is not None or r.get("label") is not None]
    for r in rows:                      # tiết kiệm RAM: model chỉ đọc cửa sổ; giữ 600 ký tự đầu làm cửa sổ dự phòng
        r["text"] = (r.get("text") or "")[:600]
    if limit and len(rows) > limit:
        rnd = random.Random(seed)
        pos = [r for r in rows if (r.get("label") or 0) == 1]
        neg = [r for r in rows if (r.get("label") or 0) != 1]
        npos = min(len(pos), max(1, int(limit * len(pos) / len(rows))))
        rows = rnd.sample(pos, npos) + rnd.sample(neg, min(len(neg), limit - npos))
    return rows


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    S, Y, IDS = [], [], []
    for b in loader:
        out = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["win_mask"].to(device),
                    b["win_rule"].to(device), b["rule_vec"].to(device), b["host_id"].to(device))
        S += torch.sigmoid(out["logit"]).float().cpu().tolist()
        Y += b["y"].tolist()
        IDS += b["ids"]
    return np.array(S), np.array(Y), IDS


def save(model, tok, cfg, d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "model.pt")
    tok.save_pretrained(d)
    (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default=str(ROOT / "models" / "ettin-encoder-32m"))
    ap.add_argument("--init", default=None, help="thư mục checkpoint giai đoạn trước (best/) để học tiếp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8, help="số incident / batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=3e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--freeze-layers", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=1.0, help="focal gamma (0 = BCE thường)")
    ap.add_argument("--pos-weight", type=float, default=-1, help="-1 = tự tính sqrt(FP/TP)")
    ap.add_argument("--mil-aux", type=float, default=0.3, help="trọng số loss phụ trên cửa sổ điểm cao nhất")
    ap.add_argument("--window-dropout", type=float, default=0.1)
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--no-host", action="store_true")
    ap.add_argument("--pooling", default="attn+max", choices=["attn+max", "attn"])
    ap.add_argument("--exclude-holdout", action="store_true")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="dừng sớm (chạy thử)")
    ap.add_argument("--eval-every", type=int, default=0, help="đánh giá mỗi N bước (0 = cuối epoch)")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    init_cfg = json.loads((Path(a.init) / "config.json").read_text(encoding="utf-8")) if a.init else None
    encoder = init_cfg["encoder"] if init_cfg else a.encoder
    tok = AutoTokenizer.from_pretrained(a.init or encoder)
    rule_names = C.rule_names(C.load_rules())

    tr = load_rows(a.train, a.exclude_holdout, a.limit_train, a.seed)
    va = load_rows(a.val, a.exclude_holdout, a.limit_val, a.seed)
    ytr = np.array([(r.get("label_soft") if r.get("label_soft") is not None else r["label"]) for r in tr], float)
    npos, nneg = float((ytr >= 0.5).sum()), float((ytr < 0.5).sum())
    pos_w = a.pos_weight if a.pos_weight > 0 else max(1.0, math.sqrt(nneg / max(npos, 1)))
    print(f"[i] train {len(tr)} (TP~{int(npos)}) | val {len(va)} | encoder {encoder} | pos_weight {pos_w:.2f} | device {device} | threads {a.threads}")

    model = HybridMIL(encoder, rule_names, use_rules=not a.no_rules, use_host=not a.no_host,
                      pooling=a.pooling, freeze_layers=a.freeze_layers).to(device)
    if a.init:
        sd = torch.load(Path(a.init) / "model.pt", map_location=device)
        own = model.state_dict()
        ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(ok, strict=False)
        print(f"[i] nạp {len(ok)}/{len(own)} tham số từ {a.init}")

    collate = make_collate(tok, a.k, a.max_len)
    dl_tr = DataLoader(IncidentDataset(tr, rule_names, tok, a.k, a.max_len, train=True, window_dropout=a.window_dropout),
                       batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
    dl_va = DataLoader(IncidentDataset(va, rule_names, tok, a.k, a.max_len), batch_size=a.bs * 2, shuffle=False,
                       collate_fn=collate, num_workers=0)

    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": head_p, "lr": a.lr_head}], weight_decay=0.01)
    total = a.max_steps or max(1, a.epochs * math.ceil(len(dl_tr) / a.accum))
    warm = max(1, int(0.06 * total))
    def lr_lambda(s):          # warmup tuyến tính rồi giảm tuyến tính về 0
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (total - s) / max(1, total - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    cfg = {"encoder": encoder, "rule_names": rule_names, "k": a.k, "max_len": a.max_len, "use_rules": not a.no_rules,
           "use_host": not a.no_host, "pooling": a.pooling, "train": a.train, "val": a.val, "init": a.init}
    logf = open(out / "log.jsonl", "a", encoding="utf-8")
    best, step, t0 = (-1.0, -1.0), 0, time.time()

    def evaluate_and_save(tag):
        nonlocal best
        s, y, _ = predict(model, dl_va, device)
        yb = (y >= 0.5).astype(int)
        rk = M.ranking(s, yb)
        thr = M.thr_for_recall(s, yb, 1.0)
        m = M.at_threshold(s, yb, thr) if thr == thr else {}
        key = (round(rk["PR_AUC"], 4) if rk["PR_AUC"] == rk["PR_AUC"] else 0.0, m.get("giam_FP_%", 0.0))
        rec = {"tag": tag, "step": step, "giay": round(time.time() - t0), **rk, **{k: m.get(k) for k in ("nguong", "giam_FP_%", "TP_sot", "alert")}}
        print("    [val]", json.dumps(rec, ensure_ascii=False))
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()
        if key > best:
            best = key
            cfg_b = {**cfg, "nguong_recall100_val": thr, "nguong_recall99_val": M.thr_for_recall(s, yb, 0.99),
                     "val_metrics": rec}
            save(model, tok, cfg_b, out / "best")
            print(f"    [*] lưu best (PR-AUC {key[0]}, giảm FP@recall100 {key[1]:.1f}%)")

    stop = False
    for ep in range(a.epochs):
        model.train()
        run_loss, nb = 0.0, 0
        for i, b in enumerate(dl_tr):
            outp = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["win_mask"].to(device),
                         b["win_rule"].to(device), b["rule_vec"].to(device), b["host_id"].to(device))
            y, w = b["y"].to(device), b["w"].to(device)
            loss = focal_bce(outp["logit"], y, w, a.gamma, pos_w)
            if a.mil_aux > 0:
                loss = loss + a.mil_aux * focal_bce(outp["inst_max"], y, w, a.gamma, pos_w)
            (loss / a.accum).backward()
            run_loss += loss.item()
            nb += 1
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    el = time.time() - t0
                    print(f"  ep{ep} step {step}/{total} loss {run_loss / nb:.4f} | {el / step:.2f}s/bước", flush=True)
                if a.eval_every and step % a.eval_every == 0:
                    evaluate_and_save(f"ep{ep}-s{step}")
                    model.train()
                if a.max_steps and step >= a.max_steps:
                    stop = True
                    break
        evaluate_and_save(f"ep{ep}-end")
        if stop:
            break
    print(f"[i] xong sau {time.time() - t0:.0f}s. Best: {out / 'best'}")


if __name__ == "__main__":
    main()
