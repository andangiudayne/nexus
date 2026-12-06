# -*- coding: utf-8 -*-
"""
Dữ liệu PHỤ cho giai đoạn 1 (học trước khái niệm "chuỗi bí mật thật hay giả" — transfer learning):
  - Secret Leak Detection in Issue Reports (Zenodo 17430335, CC BY 4.0): regex bắt ứng viên + ngữ cảnh + nhãn người
  - Prowl secrets corpus (CC BY-NC 4.0): 503k đoạn code/ticket/log/chat có nhãn secret
  - egemma-pii-secrets-synthetic (CC0): secret ẩn trong ngữ cảnh + chuỗi "trông giống secret nhưng không phải"

Đưa về cùng schema incident (1 cửa sổ / bản ghi, vector luật = 0, dest_host="aux") để dùng chung train.py.
Lưu ý chống rò rỉ nhãn: chỉ đánh dấu ⟦ ⟧ khi CẢ HAI lớp đều có chuỗi ứng viên (issue reports); Prowl/egemma không đánh dấu.

  D:\\anaconda\\python.exe -I -X utf8 code\\build_aux.py --prowl 20000 --issue 20000
"""
import argparse
import glob
import io
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def rec(i, src, text, label, group):
    return {"id": f"aux-{src}-{i}", "source": f"aux:{src}", "dest_host": "aux", "channel": "aux", "text": "",
            "windows": [{"rule": "", "match": "", "window": text[:1500]}], "rules": {}, "n_base_hits": 0,
            "label": int(label), "label_soft": float(label), "label_src": "aux", "group": group, "meta": {"kind": src}}


def issue_reports(n, rng):
    import pandas as pd
    zp = glob.glob(str(RAW / "zenodo_issue_reports_54k" / "*.zip"))
    if not zp:
        return {}
    z = zipfile.ZipFile(zp[0])
    out = {}
    for sp in ("train", "val", "test"):
        name = [x for x in z.namelist() if x.endswith(f"Data/{sp}.csv")]
        if not name:
            continue
        d = pd.read_csv(io.BytesIO(z.read(name[0])), low_memory=False)
        rows = []
        for i, r in d.iterrows():
            ctx, cand = str(r.get("context_window") or ""), str(r.get("candidate_string") or "")
            if cand and cand in ctx:
                k = ctx.index(cand)
                ctx = ctx[:k] + "⟦" + cand + "⟧" + ctx[k + len(cand):]
            elif cand:
                ctx = "⟦" + cand + "⟧\n" + ctx
            rows.append(rec(f"{sp}{i}", "issue", ctx, int(r["label"]), f"issue:{r.get('repository_url')}"))
        lim = n if sp == "train" else max(1, n // 6)
        if len(rows) > lim:
            pos = [x for x in rows if x["label"] == 1]
            neg = [x for x in rows if x["label"] == 0]
            npos = min(len(pos), lim // 3)
            rows = rng.sample(pos, npos) + rng.sample(neg, min(len(neg), lim - npos))
        out[sp] = rows
    return out


def prowl(n, rng):
    import pandas as pd
    p = RAW / "prowl_secrets" / "corpus.parquet"
    if not p.exists():
        return {}
    d = pd.read_parquet(p, columns=["text", "context", "label_binary", "source", "origin", "label_type"])
    d = d.sample(n=min(len(d), int(n * 1.3)), random_state=rng.randint(0, 10 ** 6))
    out = {"train": [], "val": [], "test": []}
    for i, r in enumerate(d.itertuples(index=False)):
        t = str(r.text)
        if isinstance(r.context, str) and r.context and r.context != t:
            t = r.context[:600] + "\n" + t
        sp = "test" if i % 20 == 0 else "val" if i % 20 == 1 else "train"
        # nguồn lấy từ repo/dataset công khai thật (creddata, hf:*) dành riêng cho val/test -> đo tổng quát hoá, không học thuộc
        if str(r.origin).startswith(("creddata", "hf:")) and sp == "train" and i % 3 == 0:
            sp = "val"
        out[sp].append(rec(i, "prowl", t, int(r.label_binary), f"prowl:{r.origin}:{r.label_type}"))
    out["train"] = out["train"][:n]
    return out


def egemma(rng):
    base = RAW / "egemma_synthetic"
    rows = []
    for f in glob.glob(str(base / "**" / "*.jsonl"), recursive=True):
        name = Path(f).stem
        parent = Path(f).parent.name
        for i, line in enumerate(open(f, encoding="utf-8")):
            try:
                e = json.loads(line)
            except Exception:
                continue
            t = e.get("text") or ""
            if parent == "llm_lookalikes":
                y = int(bool(e.get("secrets")))
            elif name in ("lookalikes", "agent_ids_lookalikes", "placeholder_names"):
                y = 0
            elif name == "national_ids_and_phones":
                continue               # PII, không phải secret
            else:
                y = int(bool(e.get("spans")))
            sp = "test" if (parent == "secrets_in_context" and name == "test") else ("val" if rng.random() < 0.1 else "train")
            rows.append((sp, rec(f"{parent}-{name}-{i}", "egemma", t, y, f"egemma:{parent}:{name}")))
    out = {"train": [], "val": [], "test": []}
    for sp, r in rows:
        out[sp].append(r)
    return out


def creddata(rng, val_frac=0.1):
    """(H11) Samsung CredData (Apache-2.0, nhãn người theo dòng). Đọc creddata_dong.jsonl do code/creddata_doc.py tạo
    (giá trị đã làm mờ cho cả T và F). Chia train/val THEO REPO NGUỒN (băm mã repo): mọi dòng của một repo nằm cùng một
    split. Đánh dấu ⟦ ⟧ quanh giá trị chỉ khi cả hai nhãn đều có vị trí giá trị với tỉ lệ gần nhau (tránh lộ nhãn)."""
    p = RAW / "creddata" / "creddata_dong.jsonl"
    if not p.exists():
        sys.exit(f"[!] chưa có {p}; chạy code/creddata_doc.py trước")
    rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
    ty_le = {y: sum(1 for r in rows if r["nhan"] == y and r.get("vi_tri")) / max(1, sum(1 for r in rows if r["nhan"] == y))
             for y in (0, 1)}
    danh_dau = abs(ty_le[0] - ty_le[1]) < 0.1
    print(f"[i] CredData: {len(rows)} dòng; tỉ lệ có vị trí giá trị F={ty_le[0]:.2f}, T={ty_le[1]:.2f} -> "
          f"{'đánh dấu' if danh_dau else 'KHÔNG đánh dấu'} ⟦ ⟧")
    out = {"train": [], "val": []}
    for i, r in enumerate(rows):
        t = r["text"]
        if danh_dau and r.get("vi_tri"):
            s, e = r["vi_tri"]
            t = t[:s] + "⟦" + t[s:e] + "⟧" + t[e:]
        sp = "val" if (int(_md5(r["repo"]), 16) % 1000) / 1000 < val_frac else "train"
        out[sp].append(rec(i, "creddata", t, r["nhan"], f"creddata:{r['repo']}"))
    return out


def _md5(s):
    import hashlib
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prowl", type=int, default=20000)
    ap.add_argument("--issue", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "aux_gd1"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--creddata", action="store_true",
                    help="(H11) thêm Samsung CredData (data/raw/creddata/creddata_dong.jsonl), chia train/val theo repo nguồn. "
                         "Các nguồn khác lấy mẫu y hệt khi không bật cờ (CredData đọc sau cùng)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    parts = {"issue": issue_reports(a.issue, rng), "prowl": prowl(a.prowl, rng), "egemma": egemma(rng)}
    if a.creddata:
        parts["creddata"] = creddata(rng)
    out = {"train": [], "val": [], "test": []}
    stats = {}
    for name, d in parts.items():
        for sp, rows in d.items():
            out[sp] += rows
            stats[f"{name}:{sp}"] = {"n": len(rows), "TP": sum(r["label"] for r in rows)}
    for sp, rows in out.items():
        rng.shuffle(rows)
        C.write_jsonl(Path(a.out) / f"{sp}.jsonl", rows)
    Path(a.out, "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
