# -*- coding: utf-8 -*-
"""(K1) Kiểm tra tập giữ kín mà KHÔNG xem nhãn test: chỉ đọc kích thước split và trường `group`.

In: kích thước train/val/test; số nhóm nguồn là file cấu hình công khai (`cfg:`) trong test giữ kín, số nhóm chung với
test của từng tập dev; và số nhóm cfg nằm ở cả train/val lẫn test (rò rỉ, phải bằng 0).
  .venv\\Scripts\\python.exe -X utf8 code\\k1_kiem_tra_giu_kin.py --giu-kin data\\processed\\k1_v4_chia4 ... --dev data\\processed\\pub_v4_cs2_n12000 ...
"""
import argparse
import json
from pathlib import Path


def nhom_cfg(p):
    s = set()
    with open(p, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                g = json.loads(x)["group"].split("|")[0]   # chỉ dùng group; không đọc label
                if g.startswith("cfg:"):
                    s.add(g)
    return s


def dem(p):
    with open(p, encoding="utf-8") as f:
        return sum(1 for x in f if x.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--giu-kin", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev_test = {Path(d).name: nhom_cfg(Path(d) / "test.jsonl") for d in a.dev}
    L = ["| Tập giữ kín | train | val | test | file cfg trong test | "
         + " | ".join(f"chung với test {k}" for k in dev_test) + " | cfg train/val ∩ test |",
         "|---" * (6 + len(dev_test)) + "|"]
    for g in a.giu_kin:
        g = Path(g)
        n = {sp: dem(g / f"{sp}.jsonl") for sp in ("train", "val", "test")}
        te = nhom_cfg(g / "test.jsonl")
        tv = nhom_cfg(g / "train.jsonl") | nhom_cfg(g / "val.jsonl")
        L.append(f"| {g.name} | {n['train']} | {n['val']} | {n['test']} | {len(te)} | "
                 + " | ".join(str(len(te & s)) for s in dev_test.values()) + f" | {len(te & tv)} |")
    print("\n".join(L))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
