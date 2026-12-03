# -*- coding: utf-8 -*-
"""
Domain-Adaptive Pre-Training (DAPT, Gururangan et al. 2020): tiếp tục huấn luyện MLM của encoder trên các CỬA SỔ
lấy từ dữ liệu KHÔNG NHÃN (benchmark công khai hoặc văn bản không nhãn khác) để encoder quen với payload JSON gửi dịch vụ LLM,
cấu hình thiết bị, tiếng Việt trộn tiếng Anh... trước khi fine-tune phân loại.

  D:\\anaconda\\python.exe -X utf8 code\\dapt_mlm.py --data data\\real\\unlabeled.jsonl,data\\processed\\pub\\train.jsonl --encoder models\\ettin-encoder-32m --out models\\ettin-32m-dapt --steps 2000
  # sau đó: train.py --encoder models\\ettin-32m-dapt ...

Chỉ dùng phần văn bản (không dùng nhãn) -> không rò rỉ nhãn. Không dùng tập test/holdout làm dữ liệu DAPT.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C        # noqa: E402
import model as _m        # noqa: E402,F401  (tắt log transformers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="các file jsonl, phân cách bằng dấu phẩy")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--mask", type=float, default=0.3, help="tỉ lệ che (ModernBERT/mmBERT dùng 30%)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.encoder)
    mlm = AutoModelForMaskedLM.from_pretrained(a.encoder).to(device)
    mlm.train()

    texts = []
    for p in a.data.split(","):
        for r in C.read_jsonl(p.strip()):
            if (r.get("meta") or {}).get("holdout"):
                continue
            texts += [w["window"].replace("⟦", "").replace("⟧", "") for w in (r.get("windows") or [])]
    texts = [t for t in texts if len(t) > 40]
    print(f"[i] {len(texts)} cửa sổ để DAPT | device {device}")
    opt = torch.optim.AdamW(mlm.parameters(), lr=a.lr, weight_decay=0.01)
    special = set(tok.all_special_ids)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        batch = random.sample(texts, min(a.bs, len(texts)))
        enc = tok(batch, truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        ids = enc["input_ids"].clone()
        labels = ids.clone()
        cand = torch.rand(ids.shape) < a.mask
        cand &= enc["attention_mask"].bool()
        for s in special:
            cand &= ids != s
        labels[~cand] = -100
        r = torch.rand(ids.shape)
        ids[cand & (r < 0.8)] = tok.mask_token_id
        rnd = cand & (r >= 0.8) & (r < 0.9)
        ids[rnd] = torch.randint(len(tok), (int(rnd.sum()),))
        loss = mlm(input_ids=ids.to(device), attention_mask=enc["attention_mask"].to(device), labels=labels.to(device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        if step % 50 == 0:
            print(f"  step {step}/{a.steps} loss {loss.item():.3f} | {(time.time() - t0) / step:.2f}s/bước", flush=True)
    mlm.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"[i] lưu encoder đã DAPT vào {a.out} -> dùng: train.py --encoder {a.out}")


if __name__ == "__main__":
    main()
