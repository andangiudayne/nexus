# -*- coding: utf-8 -*-
"""
(C1) Gom VĂN BẢN CÔNG KHAI KHÔNG NHÃN cho DAPT (dapt_mlm.py), chỉ lấy phần thuộc split TRAIN để không rò rỉ sang val/test:
  - cửa sổ của benchmark (chỉ train.jsonl, bỏ nhãn)
  - file cấu hình công khai (batfish, NetConfigQA, netpilot, netconan), cắt thành đoạn ~600 ký tự
  - session trợ lý AI lập trình (mimo, fable5), cắt đoạn
  - lệnh CLI đa hãng (multivendor_cli), gộp 8–15 lệnh / đoạn

  python -I -X utf8 code\\dapt_du_lieu.py --bench data\\processed\\pub_v2_n12000\\train.jsonl --out data\\processed\\dapt\\van_ban.jsonl

Đầu ra: JSONL {"windows": [{"window": "..."}]} — đúng định dạng dapt_mlm.py đọc.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_public_bench as B   # noqa: E402
import common as C               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cat_doan(text, n=600, buoc=500):
    text = text.strip()
    return [text[i:i + n] for i in range(0, max(1, len(text) - 100), buoc) if len(text[i:i + n].strip()) > 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data" / "processed" / "pub_v2_n12000" / "train.jsonl"),
                    help="train.jsonl của benchmark (chỉ dùng văn bản cửa sổ, không dùng nhãn)")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "dapt" / "van_ban.jsonl"))
    ap.add_argument("--max-moi-nguon", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    nguon = {}

    nguon["benchmark_train"] = [w["window"] for r in C.read_jsonl(a.bench) for w in (r.get("windows") or [])]
    nguon["cau_hinh_train"] = [d for c in B.load_configs() if c["split"] == "train" for d in cat_doan(c["text"])]
    nguon["session_train"] = [d for s in B.load_sessions() if s["split"] == "train" for m in s["messages"]
                              for b in m["content"] if b.get("type") == "text" for d in cat_doan(b.get("text", ""))]
    cli = B.load_cli_rows()
    rng.shuffle(cli)
    doan, i = [], 0
    while i < len(cli):
        k = rng.randint(8, 15)
        doan.append("\n".join(cli[i:i + k]))
        i += k
    nguon["lenh_cli"] = doan

    out = []
    for ten, v in nguon.items():
        rng.shuffle(v)
        v = v[: a.max_moi_nguon]
        print(f"[i] {ten}: {len(v)} đoạn")
        out += [{"id": f"dapt-{ten}-{j}", "windows": [{"window": t}]} for j, t in enumerate(v)]
    rng.shuffle(out)
    C.write_jsonl(a.out, out)
    print(f"[i] tổng {len(out)} đoạn -> {a.out}")


if __name__ == "__main__":
    main()
