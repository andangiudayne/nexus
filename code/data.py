# -*- coding: utf-8 -*-
"""Dataset + collate: biến bản ghi JSONL (schema trong common.py) thành tensor cho HybridMIL."""
import random

import torch
from torch.utils.data import Dataset

from model import host_bucket

SRC_WEIGHT = {"gold": 1.0, "synthetic": 1.0, "llm_agree": 0.8, "llm_single": 0.6, "llm_conflict": 0.5, "weak": 0.5, "aux": 1.0}


class IncidentDataset(Dataset):
    def __init__(self, rows, rule_names, tokenizer, k=8, max_len=192, train=False, window_dropout=0.0):
        self.rows = rows
        self.rule_names = list(rule_names)
        self.rule_idx = {n: i + 1 for i, n in enumerate(self.rule_names)}
        self.tok = tokenizer
        self.k, self.max_len, self.train, self.wdrop = k, max_len, train, window_dropout

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wins = list(r.get("windows") or [])
        if not wins:   # không có cửa sổ (chỉ khớp chuỗi DLP ghi / dữ liệu phụ): lấy đầu payload
            wins = [{"rule": "", "window": (r.get("text") or "")[:600]}]
        if self.train and self.wdrop > 0 and len(wins) > 1:      # tăng cường: bỏ ngẫu nhiên vài cửa sổ
            keep = [w for w in wins if random.random() > self.wdrop]
            wins = keep or [random.choice(wins)]
        wins = wins[: self.k]
        y = r.get("label_soft")
        if y is None:
            y = r.get("label")
        return {
            "texts": [w["window"] for w in wins],
            "win_rule": [self.rule_idx.get(w.get("rule", ""), 0) for w in wins],
            "rule_vec": [float((r.get("rules") or {}).get(n, 0)) for n in self.rule_names],
            "host": host_bucket(r.get("dest_host", "")),
            "y": float(y) if y is not None else -1.0,
            "w": SRC_WEIGHT.get(r.get("label_src", "weak"), 0.5),
            "id": r["id"],
        }


def make_collate(tokenizer, k, max_len):
    def collate(batch):
        B = len(batch)
        kk = max(len(ex["texts"]) for ex in batch)           # số cửa sổ thật nhiều nhất trong batch (<= k)
        flat = [t for ex in batch for t in ex["texts"]]
        enc = tokenizer(flat, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        L = enc["input_ids"].shape[1]                        # pad động theo chuỗi dài nhất trong batch
        ids = torch.full((B, kk, L), tokenizer.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((B, kk, L), dtype=torch.long)
        wmask = torch.zeros((B, kk), dtype=torch.bool)
        wrule = torch.zeros((B, kk), dtype=torch.long)
        pos = 0
        for b, ex in enumerate(batch):
            n = len(ex["texts"])
            ids[b, :n] = enc["input_ids"][pos:pos + n]
            att[b, :n] = enc["attention_mask"][pos:pos + n]
            wmask[b, :n] = True
            wrule[b, :n] = torch.tensor(ex["win_rule"][:n])
            pos += n
        return {
            "input_ids": ids, "attention_mask": att, "win_mask": wmask, "win_rule": wrule,
            "rule_vec": torch.tensor([ex["rule_vec"] for ex in batch], dtype=torch.float),
            "host_id": torch.tensor([ex["host"] for ex in batch], dtype=torch.long),
            "y": torch.tensor([ex["y"] for ex in batch], dtype=torch.float),
            "w": torch.tensor([ex["w"] for ex in batch], dtype=torch.float),
            "ids": [ex["id"] for ex in batch],
        }
    return collate
