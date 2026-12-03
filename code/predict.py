# -*- coding: utf-8 -*-
"""
Chấm điểm incident bằng model đã huấn luyện (chế độ SHADOW: chỉ ghi kết quả ra CSV, không đụng hệ thống DLP).

  D:\\anaconda\\python.exe -X utf8 code\\predict.py --ckpt runs\\stage2_pub\\best --data data\\processed\\pub\\test.jsonl --out runs\\stage2_pub\\du_doan_test.csv

Cột: id, dest_host, diem (P(TP)), canh_bao (1 = giữ alert theo ngưỡng recall 100% trên val), luat_khop,
     cua_so_quyet_dinh (luật của cửa sổ có điểm cao nhất), trong_so_attention.
Mặc định KHÔNG ghi nội dung evidence vào CSV (--kem-doan để ghi 120 ký tự quanh chuỗi khớp, đã che chữ số/chữ cái của giá trị).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                    # noqa: E402
from data import IncidentDataset, make_collate        # noqa: E402
from evaluate import load_model                       # noqa: E402


def che(s):
    m = re.search(r"⟦(.*?)⟧", s, re.S)
    if not m:
        return s[:120]
    v = m.group(1)
    masked = v[:4] + re.sub(r"[A-Za-z0-9]", "•", v[4:])
    a, b = max(0, m.start() - 50), m.end() + 50
    return (s[a:m.start()] + "⟦" + masked + "⟧" + s[m.end():b]).replace("\n", " ")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nguong", type=float, default=None, help="mặc định: nguong_recall100_val trong config")
    ap.add_argument("--kem-doan", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, cfg = load_model(a.ckpt, device)
    thr = a.nguong if a.nguong is not None else cfg.get("nguong_recall100_val", 0.5)
    rows = list(C.read_jsonl(a.data))
    ds = IncidentDataset(rows, cfg["rule_names"], tok, cfg["k"], cfg["max_len"])
    dl = DataLoader(ds, batch_size=16, collate_fn=make_collate(tok, cfg["k"], cfg["max_len"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_alert = 0
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "dest_host", "diem", "canh_bao", "luat_khop", "cua_so_quyet_dinh", "trong_so_attention"] + (["doan_da_che"] if a.kem_doan else []))
        i = 0
        for b in dl:
            o = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["win_mask"].to(device),
                      b["win_rule"].to(device), b["rule_vec"].to(device), b["host_id"].to(device))
            p = torch.sigmoid(o["logit"]).cpu()
            inst = o["inst"].cpu()
            att = o["attn"].cpu()
            for j in range(p.shape[0]):
                r = rows[i]
                wins = r.get("windows") or [{"rule": "", "window": ""}]
                top = int(inst[j, : max(1, len(wins[: cfg["k"]]))].argmax())
                alert = int(p[j] >= thr)
                n_alert += alert
                row = [r["id"], r.get("dest_host", ""), f"{float(p[j]):.6f}", alert,
                       " ".join(k for k, v in (r.get("rules") or {}).items() if v),
                       (wins[top].get("rule") if top < len(wins) else ""), f"{float(att[j, top]):.3f}"]
                if a.kem_doan:
                    row.append(che(wins[top]["window"]) if top < len(wins) else "")
                w.writerow(row)
                i += 1
    print(f"[i] {len(rows)} incident | ngưỡng {thr:.4f} | giữ alert {n_alert} ({100 * n_alert / max(1, len(rows)):.1f}%) -> {a.out}")


if __name__ == "__main__":
    main()
